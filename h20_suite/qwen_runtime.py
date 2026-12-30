# SPDX-License-Identifier: Apache-2.0
"""Zero-offload Qwen-Image-Edit-2509 runtime: C1+C2-ViT zero-drift frontend, Pre-RoPE capture/reuse, 3-tier async INT8 Triton supply."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import math
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from diffusers.models.transformers import transformer_qwenimage as native
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file

from .env_paths import verify_zero_offload
from .fused_int8_rope import (
    BoundedPinnedRingBuffer,
    LastReaderSlotPool,
    PreRopeInt8KV,
    apply_rope_pytorch_ref,
    copy_int8_kv_to_host_async,
    copy_tensor_to_host_async,
    encode_pre_rope_grouped_int8,
    freqs_cis_to_cos_sin,
    triton_available,
    triton_bf16_rope_k_and_v_scatter,
    triton_int8_dequant_rope_k_and_v_scatter,
)
from . import online_selector as _online_selector_mod
from .metrics import rgb_sha256
from .noisy_ffn_skip import (
    LateCFGExtrapolationConfig,
    LateCFGExtrapolationState,
    WholeSiteNoisyFFNController,
)
from .online_selector import (
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineDecision,
    OnlineSelectorConfig,
    apply_structural_guard_to_decision,
    compute_bank_version,
    evaluate_structural_guard,
)

Action = Literal["fresh", "within", "cross"]
SupplyMode = Literal["native", "resident", "sync_h2d_bf16", "async_h2d_bf16", "async_h2d_int8"]

TOTAL_STEPS = 28
BRANCHES = 2

QWEN_LIGHTNING8_STEPS = 8
QWEN_LIGHTNING8_BRANCHES = 1
QWEN_LIGHTNING8_PROBE_STEP = 2
QWEN_LIGHTNING8_WITHIN_ANCHOR_STEP = 3
QWEN_LIGHTNING8_LATE50_START_STEP = 4
QWEN_LIGHTNING8_LATE25_START_STEP = 6
QWEN_LIGHTNING8_LATE50_CALLS: tuple[int, ...] = (4, 5, 6, 7)
QWEN_LIGHTNING_8STEP_SCHEDULER_CONFIG: dict[str, Any] = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


# ---------------------------------------------------------------------------
# Pipeline Loader (Strict Zero-Weight-Offload)
# ---------------------------------------------------------------------------


def load_qwen_pipeline(model_path: str, *, device: str = "cuda:0") -> tuple[QwenImageEditPlusPipeline, dict[str, Any]]:
    """Load Qwen-Image-Edit-2509/2511 100% resident on CUDA with zero Accelerate offload hooks."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.cuda.init()
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.to(dev)
    torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t0
    offload = verify_zero_offload(pipe)
    static_mib = float(torch.cuda.memory_allocated(dev) / (1024.0**2))
    return pipe, {
        "model_path": str(model_path),
        "device": str(dev),
        "load_s": load_s,
        "static_alloc_mib": static_mib,
        **offload,
    }


def build_qwen_lightning8_scheduler() -> Any:
    """Build FlowMatchEulerDiscreteScheduler configured for Qwen-Image-Edit-2509-Lightning 8-step inference."""
    return FlowMatchEulerDiscreteScheduler.from_config(QWEN_LIGHTNING_8STEP_SCHEDULER_CONFIG)


def _strip_qwen_lora_prefixes(key: str) -> str:
    prefixes = ("base_model.model.", "transformer.", "diffusion_model.")
    changed = True
    while changed:
        changed = False
        for pref in prefixes:
            if key.startswith(pref):
                key = key[len(pref) :]
                changed = True
    return key


def fuse_qwen_lightning_lora_into_transformer(
    transformer: torch.nn.Module,
    lora_path: str | Path,
    *,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """Fuse PEFT or Kohya/ComfyUI LoRA weights (and optional .diff/.diff_b) directly into transformer in-place."""
    lora_file = Path(lora_path)
    state_dict = safetensors_load_file(str(lora_file), device="cpu")
    modules = dict(transformer.named_modules())

    buckets: dict[str, dict[str, tuple[str, torch.Tensor]]] = {}
    unmatched_keys: list[str] = []

    suffix_slots = (
        (".lora_A.weight", "down"),
        (".lora_B.weight", "up"),
        (".lora_down.weight", "down"),
        (".lora_up.weight", "up"),
        (".alpha", "alpha"),
        (".diff_b", "diff_b"),
        (".diff", "diff"),
    )

    for raw_key, tensor in state_dict.items():
        norm_key = _strip_qwen_lora_prefixes(raw_key)
        matched_slot: str | None = None
        mod_name = ""
        for suffix, slot in suffix_slots:
            if norm_key.endswith(suffix):
                mod_name = norm_key[: -len(suffix)]
                matched_slot = slot
                break
        if matched_slot is None or not mod_name or mod_name not in modules:
            unmatched_keys.append(raw_key)
            continue
        mod_bucket = buckets.setdefault(mod_name, {})
        if matched_slot in mod_bucket:
            unmatched_keys.append(raw_key)
            continue
        mod_bucket[matched_slot] = (raw_key, tensor)

    validated_loras: list[tuple[str, torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    validated_diffs: list[tuple[str, torch.nn.Module, torch.Tensor]] = []
    validated_diff_bs: list[tuple[str, torch.nn.Module, torch.Tensor]] = []

    for mod_name, entry in buckets.items():
        mod = modules[mod_name]
        has_down = "down" in entry
        has_up = "up" in entry
        if has_down and has_up:
            if getattr(mod, "weight", None) is None:
                unmatched_keys.extend([entry["down"][0], entry["up"][0]])
                if "alpha" in entry:
                    unmatched_keys.append(entry["alpha"][0])
            else:
                alpha_ten = entry["alpha"][1] if "alpha" in entry else None
                validated_loras.append((mod_name, mod, entry["down"][1], entry["up"][1], alpha_ten))
        else:
            if has_down:
                unmatched_keys.append(entry["down"][0])
            if has_up:
                unmatched_keys.append(entry["up"][0])
            if "alpha" in entry:
                unmatched_keys.append(entry["alpha"][0])

        if "diff" in entry:
            if getattr(mod, "weight", None) is None:
                unmatched_keys.append(entry["diff"][0])
            else:
                validated_diffs.append((mod_name, mod, entry["diff"][1]))

        if "diff_b" in entry:
            if getattr(mod, "bias", None) is None:
                unmatched_keys.append(entry["diff_b"][0])
            else:
                validated_diff_bs.append((mod_name, mod, entry["diff_b"][1]))

    if unmatched_keys:
        raise RuntimeError(
            f"Unmatched LoRA keys ({len(unmatched_keys)}) while fusing {lora_file}: {unmatched_keys[:10]}"
        )

    fused_modules = 0
    fused_diffs = 0
    with torch.no_grad():
        for mod_name, mod, down_t, up_t, alpha_t in validated_loras:
            rank = int(down_t.shape[0])
            if rank <= 0:
                raise RuntimeError(f"Invalid LoRA rank {rank} for module {mod_name}")
            if alpha_t is not None:
                if alpha_t.numel() != 1:
                    raise RuntimeError(f"Expected scalar alpha for module {mod_name}, got shape {tuple(alpha_t.shape)}")
                scale = (float(alpha_t.item()) / float(rank)) * float(lora_scale)
            else:
                scale = float(lora_scale)
            w = mod.weight
            delta = (
                up_t.to(device=w.device, dtype=torch.float32) @ down_t.to(device=w.device, dtype=torch.float32)
            ) * scale
            if w.shape != delta.shape:
                raise RuntimeError(
                    f"LoRA shape mismatch on {mod_name}.weight: expected {tuple(w.shape)}, got {tuple(delta.shape)}"
                )
            w.data.add_(delta.to(dtype=w.dtype))
            fused_modules += 1

        for mod_name, mod, diff_t in validated_diffs:
            w = mod.weight
            if w.shape != diff_t.shape:
                raise RuntimeError(
                    f"LoRA .diff shape mismatch on {mod_name}.weight: expected {tuple(w.shape)}, got {tuple(diff_t.shape)}"
                )
            w.data.add_(diff_t.to(device=w.device, dtype=w.dtype))
            fused_diffs += 1

        for mod_name, mod, diff_b_t in validated_diff_bs:
            b = mod.bias
            if b.shape != diff_b_t.shape:
                raise RuntimeError(
                    f"LoRA .diff_b shape mismatch on {mod_name}.bias: expected {tuple(b.shape)}, got {tuple(diff_b_t.shape)}"
                )
            b.data.add_(diff_b_t.to(device=b.device, dtype=b.dtype))
            fused_diffs += 1

    if fused_modules == 0 and fused_diffs == 0:
        raise RuntimeError(f"No LoRA weights or diffs were fused from {lora_file}")

    return {
        "backend": "direct_safetensors_inplace",
        "lora_path": str(lora_path),
        "fused_modules": fused_modules,
        "fused_diffs": fused_diffs,
        "unmatched_keys": [],
        "lora_scale": float(lora_scale),
    }


def fuse_qwen_lightning_lora(
    pipe: Any,
    lora_path: str | Path,
    *,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """Fuse Qwen-Image-Edit-2509-Lightning LoRA into ``pipe.transformer`` in-place."""
    return fuse_qwen_lightning_lora_into_transformer(pipe.transformer, lora_path, lora_scale=lora_scale)


def load_qwen_lightning8_pipeline(
    model_path: str | Path,
    lora_path: str | Path,
    *,
    device: str = "cuda:0",
) -> tuple[QwenImageEditPlusPipeline, dict[str, Any]]:
    """Load Qwen-Image-Edit-2509, swap to Lightning 8-step scheduler, and fuse Lightning LoRA in-place."""
    pipe, load_info = load_qwen_pipeline(str(model_path), device=device)
    pipe.scheduler = build_qwen_lightning8_scheduler()
    fusion_info = fuse_qwen_lightning_lora(pipe, lora_path, lora_scale=1.0)
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    load_info.update(
        {
            "lora_fusion": fusion_info,
            "scheduler_type": "FlowMatchEulerDiscreteScheduler(exponential, shift=log3)",
            "lightning_steps": QWEN_LIGHTNING8_STEPS,
            "lightning_cfg": 1.0,
        }
    )
    return pipe, load_info


# ---------------------------------------------------------------------------
# Zero-Drift C1 (VAE Latent) + C2-ViT (Per-Image Vision Transformer) Cache
# ---------------------------------------------------------------------------


def _calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    width = (target_area * ratio) ** 0.5
    height = width / ratio
    width = max(32, round(width / 32) * 32)
    height = max(32, round(height / 32) * 32)
    return int(width), int(height)


def _tensor_blake2b(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


@dataclass(frozen=True)
class _CachedViTModelOutput:
    """Preserves transformers >= 5.x ModelOutput class (e.g. BaseModelOutputWithPooling) and fields."""

    cls: type
    fields: dict[str, Any]


@dataclass(frozen=True)
class _CachedViTSeqOutput:
    """Preserves tuple/list outputs from visual backbones when return_dict=False."""

    is_list: bool
    items: tuple[Any, ...]


def _move_vit_value(val: Any, device: torch.device | str) -> Any:
    dev = torch.device(device)
    nb = dev.type == "cuda"
    if isinstance(val, torch.Tensor):
        t = val.detach().contiguous()
        return t if t.device == dev else t.to(device=dev, non_blocking=nb)
    if isinstance(val, _CachedViTModelOutput):
        return _CachedViTModelOutput(cls=val.cls, fields={k: _move_vit_value(v, dev) for k, v in val.fields.items()})
    if isinstance(val, _CachedViTSeqOutput):
        return _CachedViTSeqOutput(is_list=val.is_list, items=tuple(_move_vit_value(x, dev) for x in val.items))
    if isinstance(val, tuple):
        return tuple(_move_vit_value(x, dev) for x in val)
    if isinstance(val, list):
        return [_move_vit_value(x, dev) for x in val]
    return val


def _pack_vit_raw(raw: Any) -> Any:
    if isinstance(raw, torch.Tensor):
        return raw
    if isinstance(raw, dict):
        # Hugging Face ModelOutput subclasses OrderedDict; dict(raw.items()) keeps populated fields.
        return _CachedViTModelOutput(cls=type(raw), fields=dict(raw.items()))
    if isinstance(raw, (tuple, list)):
        return _CachedViTSeqOutput(is_list=isinstance(raw, list), items=tuple(raw))
    return raw


def _cat_vit_values(vals: list[Any]) -> Any:
    if len(vals) == 1:
        return vals[0]
    first = vals[0]
    if first is None or all(v is None for v in vals):
        return None
    if isinstance(first, torch.Tensor):
        return torch.cat(vals, dim=0)
    if isinstance(first, tuple):
        return tuple(_cat_vit_values([v[idx] for v in vals]) for idx in range(len(first)))
    if isinstance(first, list):
        return [_cat_vit_values([v[idx] for v in vals]) for idx in range(len(first))]
    return first


def _split_vit_batched_value(
    packed_val: Any,
    counts_raw: list[int],
    counts_merged: list[int],
) -> list[Any] | None:
    """Split a batched ViT forward output back into per-image packed entries."""
    n = len(counts_raw)
    if n == 0:
        return []
    if n == 1:
        return [packed_val]
    if packed_val is None:
        return [None] * n
    if isinstance(packed_val, torch.Tensor):
        if packed_val.ndim == 0:
            return None
        d0 = int(packed_val.shape[0])
        if d0 == sum(counts_merged):
            return [t.contiguous() for t in torch.split(packed_val, counts_merged, dim=0)]
        if d0 == sum(counts_raw):
            return [t.contiguous() for t in torch.split(packed_val, counts_raw, dim=0)]
        if d0 == n:
            return [t.contiguous() for t in torch.split(packed_val, 1, dim=0)]
        return None
    if isinstance(packed_val, _CachedViTModelOutput):
        split_map: dict[str, list[Any]] = {}
        for k, v in packed_val.fields.items():
            sp = _split_vit_batched_value(v, counts_raw, counts_merged)
            if sp is None:
                return None
            split_map[k] = sp
        return [_CachedViTModelOutput(cls=packed_val.cls, fields={k: split_map[k][i] for k in packed_val.fields}) for i in range(n)]
    if isinstance(packed_val, _CachedViTSeqOutput):
        split_items: list[list[Any]] = []
        for item in packed_val.items:
            sp = _split_vit_batched_value(item, counts_raw, counts_merged)
            if sp is None:
                return None
            split_items.append(sp)
        return [
            _CachedViTSeqOutput(is_list=packed_val.is_list, items=tuple(split_items[j][i] for j in range(len(packed_val.items))))
            for i in range(n)
        ]
    if isinstance(packed_val, tuple):
        split_items = []
        for item in packed_val:
            sp = _split_vit_batched_value(item, counts_raw, counts_merged)
            if sp is None:
                return None
            split_items.append(sp)
        return [tuple(split_items[j][i] for j in range(len(packed_val))) for i in range(n)]
    if isinstance(packed_val, list):
        split_items = []
        for item in packed_val:
            sp = _split_vit_batched_value(item, counts_raw, counts_merged)
            if sp is None:
                return None
            split_items.append(sp)
        return [[split_items[j][i] for j in range(len(packed_val))] for i in range(n)]
    return None


def _reassemble_vit_parts(parts: list[Any]) -> Any:
    first = parts[0]
    if isinstance(first, torch.Tensor):
        return first if len(parts) == 1 else torch.cat(parts, dim=0)
    if isinstance(first, _CachedViTModelOutput):
        rebuilt = {k: _cat_vit_values([p.fields.get(k) for p in parts]) for k in first.fields}
        return first.cls(**rebuilt)
    if isinstance(first, _CachedViTSeqOutput):
        rebuilt_items = [_cat_vit_values([p.items[idx] for p in parts]) for idx in range(len(first.items))]
        return rebuilt_items if first.is_list else tuple(rebuilt_items)
    return first


class QwenZeroDriftFrontendCache:
    """Architecture-aware lossless frontend cache: C1 VAE latents + per-image C2-ViT embeddings (LM stays full BF16)."""

    def __init__(self, *, store_on_device: str | torch.device | None = None) -> None:
        self.store_on_device = torch.device(store_on_device) if store_on_device is not None else None
        self._c1: dict[tuple[str, Any], torch.Tensor] = {}
        self._vit: dict[tuple[Any, ...], Any] = {}
        self.c1_hits = 0
        self.c1_misses = 0
        self.vit_hits = 0
        self.vit_misses = 0
        self.vit_partial_bypasses = 0

    def reset_stats(self) -> None:
        self.c1_hits = 0
        self.c1_misses = 0
        self.vit_hits = 0
        self.vit_misses = 0
        self.vit_partial_bypasses = 0

    def get_c1(self, ref_sha256: str, vae_area: int | tuple[Any, ...]) -> torch.Tensor | None:
        key_part: Any = vae_area if isinstance(vae_area, tuple) else int(vae_area)
        val = self._c1.get((str(ref_sha256), key_part))
        if val is None:
            self.c1_misses += 1
        else:
            self.c1_hits += 1
        return val

    def put_c1(self, ref_sha256: str, vae_area: int | tuple[Any, ...], packed_latent: torch.Tensor) -> None:
        t = packed_latent.detach().contiguous()
        if self.store_on_device is not None:
            t = t.to(device=self.store_on_device)
        else:
            t = t.to(device="cpu")
        key_part: Any = vae_area if isinstance(vae_area, tuple) else int(vae_area)
        self._c1[(str(ref_sha256), key_part)] = t

    def peek_vit(self, image_key: str, thw: tuple[int, int, int], *, variant: tuple[Any, ...] | None = None) -> Any:
        """Look up a cached ViT entry without mutating hit/miss counters."""
        key: tuple[Any, ...] = (str(image_key), thw) if variant is None else (str(image_key), thw, variant)
        return self._vit.get(key)

    def get_vit(self, image_key: str, thw: tuple[int, int, int], *, variant: tuple[Any, ...] | None = None) -> Any:
        key: tuple[Any, ...] = (str(image_key), thw) if variant is None else (str(image_key), thw, variant)
        val = self._vit.get(key)
        if val is None:
            self.vit_misses += 1
        else:
            self.vit_hits += 1
        return val

    def put_vit(
        self,
        image_key: str,
        thw: tuple[int, int, int],
        embeds: Any,
        *,
        variant: tuple[Any, ...] | None = None,
    ) -> None:
        dst = self.store_on_device if self.store_on_device is not None else "cpu"
        key: tuple[Any, ...] = (str(image_key), thw) if variant is None else (str(image_key), thw, variant)
        self._vit[key] = _move_vit_value(_pack_vit_raw(embeds), dst)

    def stats(self) -> dict[str, Any]:
        c1_tot = self.c1_hits + self.c1_misses
        vit_tot = self.vit_hits + self.vit_misses
        return {
            "c1_entries": len(self._c1),
            "c1_hits": self.c1_hits,
            "c1_misses": self.c1_misses,
            "c1_hit_rate": self.c1_hits / c1_tot if c1_tot else 0.0,
            "vit_entries": len(self._vit),
            "vit_hits": self.vit_hits,
            "vit_misses": self.vit_misses,
            "vit_partial_bypasses": self.vit_partial_bypasses,
            "vit_hit_rate": self.vit_hits / vit_tot if vit_tot else 0.0,
        }


@contextlib.contextmanager
def install_vit_cache_hook(
    visual_module: Any,
    cache: QwenZeroDriftFrontendCache | None,
    *,
    active_image_hashes: list[str] | None = None,
    populate: bool = True,
    require_batch_exact: bool = False,
    timer_callback: Callable[[float, float], None] | None = None,
):
    """Wrap Qwen2.5-VL ``visual`` module to cache per-image ViT embeddings without changing LM forward."""
    if cache is None and timer_callback is None:
        yield
        return

    orig_forward = visual_module.forward

    def cached_visual_forward(hidden_states: torch.Tensor, grid_thw: torch.Tensor | None = None, **kwargs: Any):
        t0 = time.perf_counter()
        dev = hidden_states.device
        ev0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        if ev0 is not None:
            torch.cuda.synchronize(dev)
            ev0.record()

        if cache is None or grid_thw is None:
            out = orig_forward(hidden_states, grid_thw=grid_thw, **kwargs)
        else:
            raw_variant = (
                kwargs.get("return_dict", None),
                bool(kwargs.get("output_hidden_states", False)),
                bool(kwargs.get("output_attentions", False)),
            )
            variant = None if raw_variant == (None, False, False) else raw_variant
            counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
            n_imgs = len(counts)
            use_explicit = active_image_hashes is not None and len(active_image_hashes) == n_imgs
            out_parts: list[Any] = [None] * n_imgs
            misses: list[tuple[int, str, tuple[int, int, int], int, torch.Tensor, torch.Tensor]] = []
            if require_batch_exact:
                eff_variant: tuple[Any, ...] = (variant, ("batch_counts", tuple(int(c) for c in counts)))
                all_items: list[tuple[int, str, tuple[int, int, int], int]] = []
                cursor = 0
                for idx, cnt in enumerate(counts):
                    cnt_int = int(cnt)
                    hs_i = hidden_states[cursor : cursor + cnt_int]
                    cursor += cnt_int
                    thw_i = grid_thw[idx : idx + 1]
                    thw_key = (int(thw_i[0, 0].item()), int(thw_i[0, 1].item()), int(thw_i[0, 2].item()))
                    img_key = active_image_hashes[idx] if use_explicit else _tensor_blake2b(hs_i)  # type: ignore[index]
                    all_items.append((idx, img_key, thw_key, cnt_int))
                    hit = cache.peek_vit(img_key, thw_key, variant=eff_variant)
                    if hit is not None:
                        out_parts[idx] = _move_vit_value(hit, dev)
                    else:
                        misses.append((idx, img_key, thw_key, cnt_int, hs_i, thw_i))
                if not misses:
                    cache.vit_hits += n_imgs
                    out = _reassemble_vit_parts(out_parts)
                else:
                    if len(misses) < n_imgs:
                        cache.vit_partial_bypasses += 1
                    cache.vit_misses += n_imgs
                    raw_batched = orig_forward(hidden_states, grid_thw=grid_thw, **kwargs)
                    if populate:
                        merge_sz = int(
                            getattr(
                                visual_module,
                                "spatial_merge_size",
                                getattr(getattr(visual_module, "config", None), "spatial_merge_size", 2),
                            )
                        )
                        merge_sq = max(1, merge_sz * merge_sz)
                        counts_raw = [item[3] for item in all_items]
                        counts_merged = [max(1, c // merge_sq) if (c % merge_sq == 0) else c for c in counts_raw]
                        packed_batched = _pack_vit_raw(raw_batched)
                        split_parts = _split_vit_batched_value(packed_batched, counts_raw, counts_merged)
                        if split_parts is not None:
                            for (_, img_key, thw_key, _), part in zip(all_items, split_parts):
                                cache.put_vit(img_key, thw_key, part, variant=eff_variant)
                    out = raw_batched
            else:
                cursor = 0
                for idx, cnt in enumerate(counts):
                    cnt_int = int(cnt)
                    hs_i = hidden_states[cursor : cursor + cnt_int]
                    cursor += cnt_int
                    thw_i = grid_thw[idx : idx + 1]
                    thw_key = (int(thw_i[0, 0].item()), int(thw_i[0, 1].item()), int(thw_i[0, 2].item()))
                    img_key = active_image_hashes[idx] if use_explicit else _tensor_blake2b(hs_i)  # type: ignore[index]
                    hit = cache.get_vit(img_key, thw_key, variant=variant)
                    if hit is not None:
                        out_parts[idx] = _move_vit_value(hit, dev)
                    else:
                        misses.append((idx, img_key, thw_key, cnt_int, hs_i, thw_i))

                if misses:
                    if len(misses) == n_imgs:
                        raw_batched = orig_forward(hidden_states, grid_thw=grid_thw, **kwargs)
                    else:
                        miss_hs = torch.cat([m[4] for m in misses], dim=0)
                        miss_thw = torch.cat([m[5] for m in misses], dim=0)
                        raw_batched = orig_forward(miss_hs, grid_thw=miss_thw, **kwargs)

                    merge_sz = int(
                        getattr(
                            visual_module,
                            "spatial_merge_size",
                            getattr(getattr(visual_module, "config", None), "spatial_merge_size", 2),
                        )
                    )
                    merge_sq = max(1, merge_sz * merge_sz)
                    counts_raw = [m[3] for m in misses]
                    counts_merged = [max(1, c // merge_sq) if (c % merge_sq == 0) else c for c in counts_raw]
                    packed_batched = _pack_vit_raw(raw_batched)
                    split_parts = _split_vit_batched_value(packed_batched, counts_raw, counts_merged)
                    if split_parts is not None:
                        for (idx, img_key, thw_key, *_), part in zip(misses, split_parts):
                            if populate:
                                cache.put_vit(img_key, thw_key, part, variant=variant)
                            out_parts[idx] = part
                        out = raw_batched if len(misses) == n_imgs else _reassemble_vit_parts(out_parts)
                    else:
                        for idx, img_key, thw_key, _, hs_i, thw_i in misses:
                            raw = orig_forward(hs_i, grid_thw=thw_i, **kwargs)
                            packed = _pack_vit_raw(raw)
                            if populate:
                                cache.put_vit(img_key, thw_key, packed, variant=variant)
                            out_parts[idx] = packed
                        out = _reassemble_vit_parts(out_parts)
                else:
                    out = _reassemble_vit_parts(out_parts)

        cuda_s = 0.0
        if ev0 is not None:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            torch.cuda.synchronize(dev)
            cuda_s = float(ev0.elapsed_time(ev1)) / 1000.0
        wall_s = time.perf_counter() - t0
        if timer_callback is not None:
            timer_callback(wall_s, cuda_s)
        return out

    visual_module.forward = cached_visual_forward
    try:
        yield
    finally:
        visual_module.forward = orig_forward


# ---------------------------------------------------------------------------
# Schedules & MAC Accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSchedule:
    """Explicit per-(step, branch, ref_k) routing table with optional per-layer recompute & retirement."""

    name: str
    steps: int
    branches: int
    n_refs: int
    actions: tuple[tuple[tuple[Action, ...], ...], ...]
    origins: tuple[tuple[tuple[int | None, ...], ...], ...]
    bank_source: str = "same_asset"  # "none" | "same_asset" | "wrong_img"
    recompute_layers: frozenset[int] = frozenset()
    retire_steps_by_ref: tuple[tuple[int, int], ...] = ()

    def retired_refs_for_call(self, call: int) -> frozenset[int]:
        if not self.retire_steps_by_ref:
            return frozenset()
        step = call // self.branches
        return frozenset(k for k, rstep in self.retire_steps_by_ref if step >= int(rstep))

    def active_kv_refs_for_call(self, call: int) -> tuple[int, ...]:
        retired = self.retired_refs_for_call(call)
        return tuple(k for k in range(self.n_refs) if k not in retired)

    def fresh_refs_for_call(self, call: int, layer_idx: int | None = None) -> tuple[int, ...]:
        step = call // self.branches
        branch = call % self.branches
        retired = self.retired_refs_for_call(call)
        if layer_idx is not None and int(layer_idx) in self.recompute_layers:
            return tuple(k for k in range(self.n_refs) if k not in retired)
        return tuple(k for k in range(self.n_refs) if k not in retired and self.actions[step][branch][k] == "fresh")

    def cached_refs_for_call(self, call: int, layer_idx: int | None = None) -> tuple[tuple[int, Action, int], ...]:
        step = call // self.branches
        branch = call % self.branches
        retired = self.retired_refs_for_call(call)
        if layer_idx is not None and int(layer_idx) in self.recompute_layers:
            return ()
        out: list[tuple[int, Action, int]] = []
        for k in range(self.n_refs):
            if k in retired:
                continue
            act = self.actions[step][branch][k]
            if act != "fresh":
                orig_step = self.origins[step][branch][k]
                assert orig_step is not None
                out.append((k, act, orig_step * self.branches + branch))
        return tuple(out)

    def within_capture_refs_for_call(self, call: int) -> tuple[int, ...]:
        step = call // self.branches
        branch = call % self.branches
        needed: list[int] = []
        for k in range(self.n_refs):
            if self.actions[step][branch][k] != "fresh":
                continue
            if any(
                self.actions[s][branch][k] == "within" and self.origins[s][branch][k] == step
                for s in range(step + 1, self.steps)
            ):
                needed.append(k)
        return tuple(needed)

    def cross_calls_needed(self) -> tuple[int, ...]:
        calls: set[int] = set()
        retired_map = dict(self.retire_steps_by_ref)
        for s in range(self.steps):
            for b in range(self.branches):
                for k in range(self.n_refs):
                    if k in retired_map and s >= retired_map[k]:
                        continue
                    if self.actions[s][b][k] == "cross":
                        orig = self.origins[s][b][k]
                        assert orig is not None
                        calls.add(orig * self.branches + b)
        return tuple(sorted(calls))


def build_qwen_schedule(
    arm_name: str,
    n_refs: int,
    *,
    steps: int = TOTAL_STEPS,
    branches: int = BRANCHES,
    retire_steps_by_ref: dict[int, int] | None = None,
) -> ArmSchedule:
    if n_refs < 1:
        raise ValueError(f"Expected n_refs >= 1, got {n_refs}")
    actions: list[list[list[Action]]] = [
        [["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    bank_source = "same_asset"

    if arm_name == "Native":
        bank_source = "none"
    elif arm_name in ("Within-R3", "Within-R1", "Within-Late50"):
        bank_source = "none"
        if arm_name == "Within-R3":
            warmup, refresh = 8, {8, 15, 22}
        elif arm_name == "Within-R1":
            warmup, refresh = 8, {8}
        elif steps == TOTAL_STEPS:  # Within-Late50: dense 0..13, refresh 14, reuse 15..27
            warmup, refresh = 14, {14}
        else:
            warmup = max(1, steps // 2 - 1)
            refresh = {warmup}
        last_refresh = {b: warmup - 1 for b in range(branches)}
        for s in range(warmup, steps):
            for b in range(branches):
                if s in refresh:
                    last_refresh[b] = s
                else:
                    for k in range(n_refs):
                        actions[s][b][k] = "within"
                        origins[s][b][k] = last_refresh[b]
    elif arm_name in (
        "Cross-R3",
        "Cross-R1",
        "Cross-SameStep-R1",
        "Cross-SameStep-Late50",
        "Cross-SameStep-Late25",
        "Cross-WrongImg-R1",
    ):
        if arm_name == "Cross-WrongImg-R1":
            bank_source = "wrong_img"
        if arm_name == "Cross-R3":
            warmup, refresh = 8, {8, 15, 22}
        elif arm_name == "Cross-SameStep-Late50":
            if steps == TOTAL_STEPS:
                warmup, refresh = 14, {14}
            else:
                warmup = max(1, steps // 2 - 1)
                refresh = {warmup}
        elif arm_name == "Cross-SameStep-Late25":
            if steps == TOTAL_STEPS:
                warmup, refresh = 21, {21}
            else:
                warmup = max(1, (3 * steps) // 4 - 1)
                refresh = {warmup}
        else:
            warmup, refresh = 8, {8}
        for s in range(warmup, steps):
            if s in refresh:
                continue
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
    elif arm_name == "Cross-StaticStep8-R1":
        for s in range(9, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = 8
    elif arm_name == "Cross-StaticStep8-Late50":
        for s in range(14, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = 8
    elif arm_name == "MixedFresh-Ref0Cross-Ref1Fresh-Paired":
        if n_refs < 2:
            raise ValueError(f"{arm_name} requires n_refs >= 2, got {n_refs}")
        for s in range(9, steps):
            for b in range(branches):
                actions[s][b][0] = "cross"
                origins[s][b][0] = s
    elif arm_name == "MixedFresh-Ref0Cross-Ref1Fresh-Late50":
        if n_refs < 2:
            raise ValueError(f"{arm_name} requires n_refs >= 2, got {n_refs}")
        for s in range(15, steps):
            for b in range(branches):
                actions[s][b][0] = "cross"
                origins[s][b][0] = s
    elif arm_name == "Cross-SameStep-Late50-All":
        start = 14 if steps == TOTAL_STEPS else max(1, steps // 2)
        for s in range(start, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
    else:
        raise ValueError(f"Unknown arm_name={arm_name!r}")

    ret_tuple = tuple(sorted((int(k), int(v)) for k, v in (retire_steps_by_ref or {}).items()))
    return ArmSchedule(
        name=arm_name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source=bank_source,
        retire_steps_by_ref=ret_tuple,
    )


def build_qwen_swap_schedule(
    n_refs: int,
    unchanged_refs: tuple[int, ...] | list[int],
    recompute_layers: tuple[int, ...] | list[int] | frozenset[int],
    *,
    reuse_start: int = 0,
    steps: int = TOTAL_STEPS,
    branches: int = BRANCHES,
    name: str = "Swap-Cross",
) -> ArmSchedule:
    """Build Probe C swap schedule where ``unchanged_refs`` read cross-round C3 outside ``recompute_layers``."""
    unchanged_set = set(int(k) for k in unchanged_refs)
    actions: list[list[list[Action]]] = [
        [["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    for s in range(reuse_start, steps):
        for b in range(branches):
            for k in unchanged_set:
                if 0 <= k < n_refs:
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
    return ArmSchedule(
        name=name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="same_asset",
        recompute_layers=frozenset(int(x) for x in recompute_layers),
    )


def remap_schedule_cross_origins_strided(
    schedule: ArmSchedule,
    *,
    start_step: int,
    stride: int,
) -> ArmSchedule:
    """Remap cross-round KV origin steps to a temporal stride grid while keeping per-ref actions identical."""
    eff_stride = int(stride)
    if eff_stride < 1:
        raise ValueError(f"anchor_step_stride must be >= 1, got {stride}")
    if eff_stride == 1:
        return schedule
    eff_start = int(start_step)
    new_origins: list[tuple[tuple[int | None, ...], ...]] = []
    for s in range(schedule.steps):
        br_rows: list[tuple[int | None, ...]] = []
        for b in range(schedule.branches):
            ref_vals: list[int | None] = []
            for k in range(schedule.n_refs):
                act = schedule.actions[s][b][k]
                orig = schedule.origins[s][b][k]
                if act == "cross" and orig is not None and s >= eff_start:
                    ref_vals.append(eff_start + ((s - eff_start) // eff_stride) * eff_stride)
                else:
                    ref_vals.append(orig)
            br_rows.append(tuple(ref_vals))
        new_origins.append(tuple(br_rows))
    return ArmSchedule(
        name=schedule.name,
        steps=schedule.steps,
        branches=schedule.branches,
        n_refs=schedule.n_refs,
        actions=schedule.actions,
        origins=tuple(new_origins),
        bank_source=schedule.bank_source,
        recompute_layers=schedule.recompute_layers,
        retire_steps_by_ref=schedule.retire_steps_by_ref,
    )


def build_3way_qwen_schedule(
    name: str,
    n_refs: int,
    ref_actions: tuple[str, ...] | list[str],
    *,
    start_step: int = 15,
    within_anchor_step: int = 14,
    steps: int = TOTAL_STEPS,
    branches: int = BRANCHES,
    anchor_step_stride: int = 1,
) -> ArmSchedule:
    """Build an explicit per-ref 3-source (cross | within | fresh) Qwen schedule."""
    if len(ref_actions) != int(n_refs):
        raise ValueError(f"Expected {n_refs} ref_actions, got {len(ref_actions)}")
    eff_stride = int(anchor_step_stride)
    if eff_stride < 1:
        raise ValueError(f"anchor_step_stride must be >= 1, got {anchor_step_stride}")
    for act in ref_actions:
        if act not in ("cross", "within", "fresh"):
            raise ValueError(f"Unsupported 3-way ref action: {act!r}")
    actions: list[list[list[Action]]] = [
        [["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    eff_start = max(0, min(int(start_step), steps))
    eff_anc = max(0, min(int(within_anchor_step), max(0, eff_start - 1)))
    has_cross = False
    for s in range(eff_start, steps):
        for b in range(branches):
            for k, act in enumerate(ref_actions):
                if act == "cross":
                    has_cross = True
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = eff_start + ((s - eff_start) // eff_stride) * eff_stride
                elif act == "within":
                    actions[s][b][k] = "within"
                    origins[s][b][k] = eff_anc
    return ArmSchedule(
        name=name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="same_asset" if has_cross else "none",
    )


def build_aging_handoff_qwen_schedule(
    name: str,
    n_refs: int,
    *,
    start_step: int = 15,
    within_anchor_step: int = 14,
    handoff_age_by_ref: tuple[int | None, ...] | list[int | None],
    refresh_steps: tuple[int, ...] = (),
    steps: int = TOTAL_STEPS,
    branches: int = BRANCHES,
    anchor_step_stride: int = 1,
) -> ArmSchedule:
    """Build per-ref aging within->cross handoff Qwen schedule with optional refresh resets."""
    n_refs_i = int(n_refs)
    if len(handoff_age_by_ref) != n_refs_i:
        raise ValueError(f"Expected {n_refs_i} handoff_age_by_ref entries, got {len(handoff_age_by_ref)}")
    eff_stride = int(anchor_step_stride)
    if eff_stride < 1:
        raise ValueError(f"anchor_step_stride must be >= 1, got {anchor_step_stride}")

    actions: list[list[list[Action]]] = [
        [["fresh" for _ in range(n_refs_i)] for _ in range(branches)] for _ in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs_i)] for _ in range(branches)] for _ in range(steps)
    ]
    eff_start = max(0, min(int(start_step), steps))
    eff_anc = max(0, min(int(within_anchor_step), max(0, eff_start - 1)))
    refresh_set = {int(r) for r in refresh_steps if eff_start <= int(r) < steps}
    cur_anchor = [eff_anc] * n_refs_i
    has_cross = False

    for s in range(eff_start, steps):
        if s in refresh_set:
            for k in range(n_refs_i):
                cur_anchor[k] = s
            continue
        for k in range(n_refs_i):
            h_k = handoff_age_by_ref[k]
            if h_k is None:
                continue
            age = s - cur_anchor[k]
            if age <= int(h_k):
                for b in range(branches):
                    actions[s][b][k] = "within"
                    origins[s][b][k] = cur_anchor[k]
            else:
                has_cross = True
                orig_s = eff_start + ((s - eff_start) // eff_stride) * eff_stride
                for b in range(branches):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = orig_s

    return ArmSchedule(
        name=name,
        steps=steps,
        branches=branches,
        n_refs=n_refs_i,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="same_asset" if has_cross else "none",
    )


def _resolve_per_ref_aging_params_compat(
    decision: OnlineDecision,
    cfg: OnlineSelectorConfig,
    n_refs: int,
) -> tuple[dict[int, int], dict[int, int]]:
    fn = getattr(_online_selector_mod, "resolve_per_ref_aging_params", None)
    if callable(fn):
        return fn(decision, cfg, n_refs)
    default_start = int(cfg.reuse_start_cross)
    default_h = max(0, int(getattr(cfg, "handoff_age", 0) or 0))
    return (
        {k: default_start for k in range(int(n_refs))},
        {k: default_h for k in range(int(n_refs))},
    )


def mutate_qwen_schedule_from_decision(
    base_schedule: ArmSchedule,
    decision: OnlineDecision,
    cfg: OnlineSelectorConfig,
) -> ArmSchedule:
    """Build updated remaining-step schedule right after GPU probe step finishes."""
    steps = int(base_schedule.steps)
    branches = int(base_schedule.branches)
    n_refs = int(base_schedule.n_refs)
    actions: list[list[list[Action]]] = [
        [list(base_schedule.actions[s][b]) for b in range(branches)] for s in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [list(base_schedule.origins[s][b]) for b in range(branches)] for s in range(steps)
    ]

    refresh_steps = tuple(sorted({int(r) for r in (getattr(cfg, "refresh_steps", ()) or ()) if 0 <= int(r) < steps}))
    refresh_set = set(refresh_steps)
    has_cross = False

    if decision.fallback_mode != "full_fresh":
        if cfg.mode == "cross":
            late25_s = 22 if steps == TOTAL_STEPS else max(int(cfg.probe_step) + 1, (3 * steps) // 4)
            stride = max(1, int(getattr(cfg, "anchor_step_stride", 1)))
            start_step_by_ref, handoff_age_by_ref = _resolve_per_ref_aging_params_compat(decision, cfg, n_refs)
            for k in decision.reuse_refs:
                if not (0 <= k < n_refs):
                    continue
                start_k = late25_s if decision.fallback_mode == "late25" else int(start_step_by_ref.get(k, cfg.reuse_start_cross))
                start_k = max(0, min(start_k, steps))
                h_k = max(0, int(handoff_age_by_ref.get(k, getattr(cfg, "handoff_age", 0) or 0)))
                cur_anchor_k = max(0, start_k - 1)
                for s in range(start_k, steps):
                    if s in refresh_set:
                        for b in range(branches):
                            actions[s][b][k] = "fresh"
                            origins[s][b][k] = None
                        cur_anchor_k = s
                        continue
                    age = s - cur_anchor_k
                    can_within = (h_k > 0) and (cur_anchor_k >= int(cfg.probe_step)) and (1 <= age <= h_k)
                    if can_within:
                        for b in range(branches):
                            actions[s][b][k] = "within"
                            origins[s][b][k] = cur_anchor_k
                    else:
                        has_cross = True
                        orig_s = s if stride == 1 else (start_k + ((s - start_k) // stride) * stride)
                        for b in range(branches):
                            actions[s][b][k] = "cross"
                            origins[s][b][k] = orig_s
        else:
            anc_s = int(cfg.within_anchor_step)
            cur_anchor = anc_s
            for s in range(anc_s + 1, steps):
                if s in refresh_set:
                    cur_anchor = s
                    continue
                for b in range(branches):
                    for k in decision.reuse_refs:
                        if 0 <= k < n_refs:
                            actions[s][b][k] = "within"
                            origins[s][b][k] = cur_anchor

    bank_source = (
        "same_asset"
        if (cfg.mode == "cross" and has_cross)
        else "none"
    )
    return ArmSchedule(
        name=base_schedule.name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source=bank_source,
        recompute_layers=base_schedule.recompute_layers,
        retire_steps_by_ref=base_schedule.retire_steps_by_ref,
    )


def _sanitize_qwen_decision_against_bank(
    decision: OnlineDecision,
    cross_bank: PreRopeQwenKVBank | None,
    group_sizes: list[int] | None,
    mode: str,
    *,
    current_hashes: list[str] | tuple[str, ...] | None = None,
    guard_policy: Literal["off", "slot_identity", "slot_and_drop", "strict_set"] = "slot_and_drop",
) -> OnlineDecision:
    """Apply deterministic structural identity/version guard and VAE token check against ``cross_bank``."""
    if mode != "cross":
        return decision
    bank_ref_lens: dict[int, int] = {}
    if cross_bank is not None and cross_bank.entries:
        for (_, _, ref_k), val in cross_bank.entries.items():
            rk = int(ref_k)
            if rk not in bank_ref_lens:
                bank_ref_lens[rk] = int(val.seq_len) if isinstance(val, PreRopeInt8KV) else int(val[0].shape[1])
    cur_ref_tokens = list(group_sizes[1:]) if group_sizes is not None and len(group_sizes) > 1 else None
    n_refs = (
        len(cur_ref_tokens)
        if cur_ref_tokens is not None
        else (len(current_hashes) if current_hashes is not None else len(decision.per_ref_scores))
    )
    guard = evaluate_structural_guard(
        n_refs=n_refs,
        current_hashes=current_hashes,
        bank_present_refs=set(bank_ref_lens.keys()),
        bank_ref_lens=bank_ref_lens,
        current_ref_tokens=cur_ref_tokens,
        bank_ref_sha_by_k=cross_bank.ref_sha_by_k if cross_bank is not None else None,
        bank_source_ref_hashes=cross_bank.source_ref_hashes if cross_bank is not None else None,
        policy=guard_policy,
    )
    return apply_structural_guard_to_decision(decision, guard, mode)


def image_groups(img_shapes: list[list[tuple[int, int, int]]]) -> list[int]:
    return [int(math.prod(shape)) for shape in img_shapes[0]]


def _qwen_root_rows(name: str, n_image: int, n_text: int, time_rows: int) -> int | None:
    if name in ("img_in", "proj_out"):
        return n_image
    if name == "txt_in":
        return n_text
    if name.startswith("time_text_embed."):
        return time_rows
    if name.startswith("norm_out."):
        return 1
    return None


def _qwen_block_rows(name: str, n_text: int, active_img: int, time_rows: int) -> int | None:
    if name.startswith("img_mod."):
        return time_rows
    if name.startswith("txt_mod."):
        return 1
    if name.startswith("img_mlp."):
        return active_img
    if name.startswith("txt_mlp.") or any(tok in name for tok in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")):
        return n_text
    if name.startswith("attn."):
        return active_img
    return None


def per_ref_qwen_call_macs(
    model: Any,
    group_sizes: list[int],
    fresh_refs: tuple[int, ...] | list[int],
    n_text: int,
    batch: int = 1,
    active_kv_refs: tuple[int, ...] | list[int] | None = None,
) -> dict[str, int]:
    """Compute exact 60-layer call MACs (or helper base when per-layer breakdown is needed)."""
    n_out = int(group_sizes[0])
    kv_refs = tuple(range(len(group_sizes) - 1)) if active_kv_refs is None else tuple(active_kv_refs)
    n_image_kv = n_out + sum(int(group_sizes[k + 1]) for k in kv_refs)
    n_image_full = sum(int(x) for x in group_sizes)
    fresh_set = set(int(k) for k in fresh_refs)
    active_img = n_out + sum(int(group_sizes[k + 1]) for k in fresh_set)
    time_rows = 2 if bool(getattr(model, "zero_cond_t", False)) else 1

    root_linear = 0
    block_linear = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        rows = _qwen_root_rows(name, n_image_full, int(n_text), time_rows)
        if rows is not None:
            root_linear += int(batch) * int(rows) * int(module.in_features) * int(module.out_features)
            continue
        if name.startswith("transformer_blocks."):
            _, _, rest = name.partition(".")
            _, _, tail = rest.partition(".")
            brows = _qwen_block_rows(tail, int(n_text), active_img, time_rows)
            if brows is not None:
                block_linear += int(batch) * int(brows) * int(module.in_features) * int(module.out_features)
                continue
        raise ValueError(f"Unaccounted Qwen linear module: {name}")

    n_blocks = len(model.transformer_blocks)
    head_dim = int(model.config.attention_head_dim)
    heads = int(model.inner_dim) // head_dim
    seq_q = int(n_text) + active_img
    seq_k = int(n_text) + n_image_kv
    attention = int(2 * batch * n_blocks * seq_q * seq_k * heads * head_dim)
    per_block_linear = block_linear // max(1, n_blocks)
    per_block_attn = attention // max(1, n_blocks)
    return {
        "linear": int(root_linear + block_linear),
        "attention": int(attention),
        "total": int(root_linear + block_linear + attention),
        "root_linear": int(root_linear),
        "per_block_total": int(per_block_linear + per_block_attn),
    }


# ---------------------------------------------------------------------------
# Pre-RoPE KV Bank (BF16 or Grouped-INT8) + CFG Velocity Tracker
# ---------------------------------------------------------------------------


@dataclass
class PreRopeQwenKVBank:
    """Host-RAM (or GPU-local within_bank) Pre-RoPE K/V bank keyed by ``(call, layer, ref_k)``."""

    payload_dtype: Literal["bf16", "int8"] = "int8"
    group_size: int = 32
    pin_memory: bool = True
    packed_int8: bool = False
    keep_on_device: bool = False
    group_sizes: list[int] | None = None
    n_layers: int = 0
    sigmas: list[float] = field(default_factory=list)
    capture_calls: tuple[int, ...] = ()
    entries: dict[tuple[int, int, int], Any] = field(default_factory=dict)
    ref_sha_by_k: dict[int, str] = field(default_factory=dict)
    source_ref_hashes: tuple[str, ...] = ()
    bank_version: str = ""
    encode_seconds: float = 0.0
    d2h_seconds: float = 0.0
    d2h_bytes: int = 0

    def put_from_device(
        self,
        call: int,
        layer: int,
        ref_k: int,
        k_pre: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        copy_stream: Any = None,
    ) -> None:
        key = (int(call), int(layer), int(ref_k))
        if self.keep_on_device:
            self.entries[key] = (
                k_pre.detach().to(torch.bfloat16).contiguous(),
                v_raw.detach().to(torch.bfloat16).contiguous(),
            )
            return
        if self.payload_dtype == "int8":
            t0 = time.perf_counter()
            packed = encode_pre_rope_grouped_int8(
                k_pre.detach().to(torch.bfloat16),
                v_raw.detach().to(torch.bfloat16),
                layout="qwen",
                group_size=self.group_size,
                scale_dtype=torch.float16,
            )
            self.encode_seconds += time.perf_counter() - t0
            t1 = time.perf_counter()
            cpu_packed = copy_int8_kv_to_host_async(
                packed, copy_stream=copy_stream, pin_memory=self.pin_memory, packed_blob=self.packed_int8
            )
            if self.pin_memory and torch.cuda.is_available():
                chk = cpu_packed.packed_blob if cpu_packed.packed_blob is not None else cpu_packed.k_int8
                if not chk.is_pinned():
                    self.pin_memory = False
            self.d2h_seconds += time.perf_counter() - t1
            self.d2h_bytes += cpu_packed.compressed_bytes
            self.entries[key] = cpu_packed
        else:
            t1 = time.perf_counter()
            k_b = k_pre.detach().to(torch.bfloat16).contiguous()
            v_b = v_raw.detach().to(torch.bfloat16).contiguous()
            pair = (
                copy_tensor_to_host_async(k_b, copy_stream=copy_stream, pin_memory=self.pin_memory),
                copy_tensor_to_host_async(v_b, copy_stream=copy_stream, pin_memory=self.pin_memory),
            )
            if self.pin_memory and torch.cuda.is_available() and not pair[0].is_pinned():
                self.pin_memory = False
            self.d2h_seconds += time.perf_counter() - t1
            self.d2h_bytes += int(k_b.numel() * 2 + v_b.numel() * 2)
            self.entries[key] = pair

    def finalize_stream(self, copy_stream: Any) -> None:
        """Synchronize pending async D2H transfers and add host wait time."""
        if copy_stream is not None:
            t0 = time.perf_counter()
            copy_stream.synchronize()
            self.d2h_seconds += time.perf_counter() - t0

    def to_int8_copy(
        self,
        *,
        group_size: int = 32,
        pin_memory: bool = True,
        packed: bool = False,
    ) -> PreRopeQwenKVBank:
        """Convert a BF16 CPU bank to Pre-RoPE Grouped-INT8 CPU bank without rerunning the source round."""
        if self.payload_dtype == "int8" and (not packed or all(getattr(v, "is_packed", False) for v in self.entries.values())):
            return self
        use_pin = bool(pin_memory and torch.cuda.is_available())
        out = PreRopeQwenKVBank(
            payload_dtype="int8",
            group_size=group_size,
            pin_memory=use_pin,
            packed_int8=bool(packed),
            group_sizes=list(self.group_sizes) if self.group_sizes is not None else None,
            n_layers=self.n_layers,
            sigmas=list(self.sigmas),
            capture_calls=self.capture_calls,
            ref_sha_by_k=dict(self.ref_sha_by_k),
            source_ref_hashes=tuple(self.source_ref_hashes),
            bank_version=self.bank_version,
        )
        t0 = time.perf_counter()
        for key, val in self.entries.items():
            if isinstance(val, PreRopeInt8KV):
                pkt = val.pack_contiguous(pin_memory=use_pin) if packed else (val.pin_memory() if use_pin else val)
            else:
                k_cpu, v_cpu = val
                pkt = encode_pre_rope_grouped_int8(
                    k_cpu, v_cpu, layout="qwen", group_size=group_size, scale_dtype=torch.float16
                )
                if packed:
                    pkt = pkt.pack_contiguous(pin_memory=use_pin)
                elif use_pin:
                    pkt = pkt.pin_memory()
            out.entries[key] = pkt
            out.d2h_bytes += pkt.compressed_bytes
        out.encode_seconds = time.perf_counter() - t0
        return out

    @property
    def nbytes(self) -> int:
        total = 0
        for val in self.entries.values():
            if isinstance(val, PreRopeInt8KV):
                total += val.compressed_bytes
            else:
                k, v = val
                total += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        return total

    def clear(self) -> None:
        self.entries.clear()


class CFGVelocityTracker:
    """Non-mutating FP32 CFG velocity & difference-amplification observer."""

    def __init__(self, n_out: int, *, store_diffs: bool = False, native_diffs: list[torch.Tensor] | None = None, warmup_steps: int = 8) -> None:
        self.n_out = int(n_out)
        self.store_diffs = bool(store_diffs)
        self.native_diffs = native_diffs
        self.warmup_steps = int(warmup_steps)
        self.records: list[dict[str, float | int | None]] = []
        self.diffs: list[torch.Tensor] = []
        self._pending_pos: torch.Tensor | None = None
        self._call = 0

    def reset(self) -> None:
        self.records.clear()
        self.diffs.clear()
        self._pending_pos = None
        self._call = 0

    @staticmethod
    def _extract(output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (tuple, list)):
            return output[0]
        if hasattr(output, "sample"):
            return output.sample
        raise TypeError(f"Unsupported output: {type(output)}")

    def hook(self, _module: Any, _args: Any, output: Any) -> None:
        pred = self._extract(output)[:, : self.n_out].detach().to(device="cpu", dtype=torch.float32)
        branch = self._call % 2
        self._call += 1
        if branch == 0:
            self._pending_pos = pred
            return
        if self._pending_pos is None:
            raise RuntimeError("Negative CFG branch observed without positive branch")
        e_pos = self._pending_pos
        self._pending_pos = None
        e_neg = pred
        vdiff = e_pos - e_neg
        ep, en, vd = e_pos.reshape(-1), e_neg.reshape(-1), vdiff.reshape(-1)
        norm_diff = float(torch.linalg.vector_norm(vd, ord=2).item())
        step = len(self.records)
        delta_vdiff_l2 = None
        cancel_amp = None
        if self.native_diffs is not None and step < len(self.native_diffs):
            nat_vd = self.native_diffs[step].reshape(-1)
            nat_norm = float(torch.linalg.vector_norm(nat_vd, ord=2).item())
            delta_vdiff_l2 = float(torch.linalg.vector_norm(vd - nat_vd, ord=2).item())
            cancel_amp = float(norm_diff / (nat_norm + 1e-8))
        if self.store_diffs:
            self.diffs.append(vdiff)
        self.records.append({"step": step, "norm_diff": norm_diff, "delta_vdiff_l2": delta_vdiff_l2, "cancel_amp": cancel_amp})

    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {"steps": 0}
        post = [r for r in self.records if int(r["step"]) > self.warmup_steps]
        out: dict[str, Any] = {"steps": len(self.records)}
        if self.native_diffs is not None:
            out["post_warmup_mean_cancel_amp"] = (
                sum(float(r["cancel_amp"]) for r in post if r["cancel_amp"] is not None) / max(1, len(post))
            )
            out["post_warmup_max_cancel_amp"] = max(
                (float(r["cancel_amp"]) for r in post if r["cancel_amp"] is not None), default=None
            )
            out["post_warmup_mean_delta_vdiff_l2"] = (
                sum(float(r["delta_vdiff_l2"]) for r in post if r["delta_vdiff_l2"] is not None) / max(1, len(post))
            )
        return out


# ---------------------------------------------------------------------------
# Per-Block Pre-RoPE Forward + Full / Fused Supply Runtime
# ---------------------------------------------------------------------------


PROBE_ATTN_LAYERS = frozenset((0, 15, 30, 45, 59))
PROBE_DRIFT_LAYERS = frozenset((0, 15, 30, 45, 59))


def _measure_noisy_to_ref_attn_mass(
    noisy_q: torch.Tensor,
    key_full: torch.Tensor,
    ref_slices_in_key: dict[int, tuple[int, int]],
) -> dict[int, float]:
    """Compute exact chunked softmax attention mass from noisy Q tokens onto each ref KV slice."""
    if not ref_slices_in_key:
        return {}
    # noisy_q: [1, n_out, H, D], key_full: [1, S_k, H, D]
    q = noisy_q[0].transpose(0, 1).float()  # [H, n_out, D]
    k_t = key_full[0].permute(1, 2, 0).float()  # [H, D, S_k]
    n_heads, n_out, head_dim = q.shape
    scale = 1.0 / math.sqrt(float(head_dim))
    ref_sums: dict[int, float] = {ref_k: 0.0 for ref_k in ref_slices_in_key}
    chunk = 128
    for s0 in range(0, n_out, chunk):
        q_c = q[:, s0 : s0 + chunk, :]
        logits = torch.bmm(q_c, k_t) * scale  # [H, c, S_k]
        probs = torch.softmax(logits, dim=-1)
        for ref_k, (rs, re) in ref_slices_in_key.items():
            if re > rs:
                ref_sums[ref_k] += float(probs[:, :, rs:re].sum().item())
    denom = float(n_heads * max(1, n_out))
    return {ref_k: val / denom for ref_k, val in ref_sums.items()}


def _compute_kv_pair_drift(
    k_pre: torch.Tensor,
    v_raw: torch.Tensor,
    ref_entry: Any,
) -> dict[str, float]:
    """Compute relative RMS and cosine similarity against a reference bank entry."""
    if isinstance(ref_entry, PreRopeInt8KV):
        from .fused_int8_rope import dequantize_grouped_int8

        k_ref = dequantize_grouped_int8(ref_entry.k_int8, ref_entry.k_scale, out_dtype=torch.float32).cpu()
        v_ref = dequantize_grouped_int8(ref_entry.v_int8, ref_entry.v_scale, out_dtype=torch.float32).cpu()
    else:
        k_ref, v_ref = ref_entry
        k_ref = k_ref.detach().float().cpu()
        v_ref = v_ref.detach().float().cpu()
    k_cur = k_pre.detach().float().cpu()
    v_cur = v_raw.detach().float().cpu()
    k_rel = float((k_cur - k_ref).norm() / k_ref.norm().clamp_min(1e-8))
    v_rel = float((v_cur - v_ref).norm() / v_ref.norm().clamp_min(1e-8))
    k_cos = float(F.cosine_similarity(k_cur.reshape(1, -1), k_ref.reshape(1, -1), dim=-1).item())
    v_cos = float(F.cosine_similarity(v_cur.reshape(1, -1), v_ref.reshape(1, -1), dim=-1).item())
    return {"k_rel_rms": k_rel, "v_rel_rms": v_rel, "k_cos": k_cos, "v_cos": v_cos}


def _rotate_qwen(tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return native.apply_rotary_emb_qwen(tensor, freqs, use_real=False)


class _QwenPreRoPECaptureProcessor:
    """Drop-in processor on full-fresh capture calls: exact native math + Pre-RoPE capture/drift/attn."""

    def __init__(self, layer_idx: int, orig_processor: Any, ctx: _QwenRunCtx) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_processor = orig_processor
        self.ctx = ctx
        self._attention_backend = getattr(orig_processor, "_attention_backend", None)
        self._parallel_config = getattr(orig_processor, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: torch.FloatTensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        ctx = self.ctx
        call = ctx.call
        step = call // ctx.schedule.branches
        branch = call % ctx.schedule.branches
        fresh_refs = ctx.schedule.fresh_refs_for_call(call, self.layer_idx)
        need_cross = ctx.capture_bank is not None and call in ctx.capture_calls
        within_needed = set(ctx.schedule.within_capture_refs_for_call(call))
        if step in ctx.proactive_within_capture_steps:
            within_needed.update(fresh_refs)
        need_drift = (
            ctx.drift_reference_bank is not None
            and branch == 0
            and step in ctx.drift_probe_steps
            and self.layer_idx in PROBE_DRIFT_LAYERS
        )
        need_attn_probe = ctx.measure_noisy_to_ref_attn and branch == 0 and self.layer_idx in PROBE_ATTN_LAYERS
        need_sketch = (
            ctx.capture_sketch_bank is not None
            and branch == 0
            and step == ctx.capture_sketch_bank.probe_step
            and self.layer_idx in ctx.capture_sketch_bank.probe_layers
        )
        need_online_obs = (
            ctx.online_observer is not None
            and branch == 0
            and step == ctx.online_observer.probe_step
            and self.layer_idx in ctx.online_observer.probe_layers
        )
        if len(fresh_refs) != ctx.schedule.n_refs or (
            not need_cross and not within_needed and not need_drift and not need_attn_probe and not need_sketch and not need_online_obs
        ):
            return self.orig_processor(
                attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, attention_mask, image_rotary_emb
            )

        seq_txt = encoder_hidden_states.shape[1]
        img_query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        img_key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        img_value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        txt_query = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
        txt_key = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
        txt_value = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        # Capture Pre-RoPE K and raw V for reference slices right after norm_k
        assert ctx.group_sizes is not None
        cursor = int(ctx.group_sizes[0])
        for ref_k in range(ctx.schedule.n_refs):
            sz = int(ctx.group_sizes[ref_k + 1])
            kk = img_key[:, cursor : cursor + sz]
            vv = img_value[:, cursor : cursor + sz]
            if need_cross and ctx.capture_bank is not None:
                ctx.capture_bank.put_from_device(call, self.layer_idx, ref_k, kk, vv, copy_stream=ctx.capture_stream)
            if ref_k in within_needed:
                ctx.within_bank.put_from_device(call, self.layer_idx, ref_k, kk, vv, copy_stream=None)
                ctx.actual_within_anchor_captures_set.add((int(step), int(branch), int(ref_k)))
            if need_drift and ctx.drift_reference_bank is not None:
                ref_entry = ctx.drift_reference_bank.entries.get((call, self.layer_idx, ref_k))
                if ref_entry is not None:
                    ctx.drift_records.append(
                        {
                            "step": step,
                            "layer": self.layer_idx,
                            "ref_idx": ref_k,
                            **_compute_kv_pair_drift(kk, vv, ref_entry),
                        }
                    )
            if need_sketch and ctx.capture_sketch_bank is not None:
                ctx.capture_sketch_bank.put_from_device(self.layer_idx, ref_k, kk)
            if need_online_obs and ctx.online_observer is not None:
                ctx.online_observer.observe_layer(self.layer_idx, ref_k, kk)
            cursor += sz

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = _rotate_qwen(img_query, img_freqs)
            img_key = _rotate_qwen(img_key, img_freqs)
            txt_query = _rotate_qwen(txt_query, txt_freqs)
            txt_key = _rotate_qwen(txt_key, txt_freqs)

        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)

        if need_attn_probe:
            n_out = int(ctx.group_sizes[0])
            ref_slices: dict[int, tuple[int, int]] = {}
            pos = seq_txt + n_out
            for ref_k in range(ctx.schedule.n_refs):
                sz = int(ctx.group_sizes[ref_k + 1])
                ref_slices[ref_k] = (pos, pos + sz)
                pos += sz
            masses = _measure_noisy_to_ref_attn_mass(img_query[:, :n_out], joint_key, ref_slices)
            ctx.attn_mass_records.append({"step": step, "layer": self.layer_idx, "masses": masses})

        joint_hidden_states = native.dispatch_attention_fn(
            joint_query,
            joint_key,
            joint_value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=getattr(self.orig_processor, "_attention_backend", None),
            parallel_config=getattr(self.orig_processor, "_parallel_config", None),
        )
        joint_hidden_states = joint_hidden_states.flatten(2, 3).to(joint_query.dtype)
        txt_attn_output = attn.to_add_out(joint_hidden_states[:, :seq_txt, :])
        img_attn_output = attn.to_out[0](joint_hidden_states[:, seq_txt:, :])
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)
        return img_attn_output, txt_attn_output


class _QwenRunCtx:
    def __init__(
        self,
        schedule: ArmSchedule,
        *,
        supply_mode: SupplyMode,
        cross_bank: PreRopeQwenKVBank | None,
        capture_bank: PreRopeQwenKVBank | None,
        capture_calls: frozenset[int],
        resident_gpu_bank: dict[tuple[int, int, int], Any] | None = None,
        resident_mode: str = "none",
        full_resident_required_bytes: int = 0,
        full_resident_fits_hbm: bool = True,
        ring_buf: BoundedPinnedRingBuffer | None = None,
        slot_pool: LastReaderSlotPool | None = None,
        capture_stream: Any = None,
        use_triton: bool = True,
        drift_reference_bank: PreRopeQwenKVBank | None = None,
        drift_probe_steps: tuple[int, ...] = (),
        measure_noisy_to_ref_attn: bool = False,
        max_n_text: int = 0,
        packed_int8: bool = False,
        capture_sketch_bank: GpuSketchBank | None = None,
        online_observer: GpuOnlineDriftObserver | None = None,
        proactive_within_capture_steps: frozenset[int] = frozenset(),
        noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
    ) -> None:
        self.schedule = schedule
        self.supply_mode = supply_mode
        self.cross_bank = cross_bank
        self.capture_bank = capture_bank
        self.capture_calls = capture_calls
        self.within_bank = PreRopeQwenKVBank(payload_dtype="bf16", keep_on_device=True)
        self.resident_gpu_bank = resident_gpu_bank if resident_gpu_bank is not None else {}
        self.resident_mode = resident_mode
        self.full_resident_required_bytes = int(full_resident_required_bytes)
        self.full_resident_fits_hbm = bool(full_resident_fits_hbm)
        self.resident_staging_excluded_s = 0.0
        self.ring_buf = ring_buf
        self.slot_pool = slot_pool
        self.capture_stream = capture_stream
        self.use_triton = use_triton
        self.drift_reference_bank = drift_reference_bank
        self.drift_probe_steps = frozenset(int(s) for s in drift_probe_steps)
        self.measure_noisy_to_ref_attn = bool(measure_noisy_to_ref_attn)
        self.drift_records: list[dict[str, Any]] = []
        self.attn_mass_records: list[dict[str, Any]] = []
        self.max_n_text = int(max_n_text)
        self.packed_int8 = bool(packed_int8)
        self.capture_sketch_bank = capture_sketch_bank
        self.online_observer = online_observer
        self.proactive_within_capture_steps = frozenset(int(s) for s in proactive_within_capture_steps)
        self.noisy_ffn_ctrl = noisy_ffn_ctrl
        self.ffn_row_macs_by_layer: dict[int, int] = {}
        self.actual_within_anchor_captures_set: set[tuple[int, int, int]] = set()
        self.actual_within_origins_read: set[int] = set()
        self.actual_cross_origins_read: set[int] = set()

        self.call = -1
        self.group_sizes: list[int] | None = None
        self.n_text = 0
        self.sigmas: list[float] = []
        self.mac_cache: dict[tuple[int, tuple[int, ...], tuple[int, ...]], dict[str, int]] = {}
        self.theoretical_native = 0
        self.theoretical_method = 0
        self.h2d_bytes = 0
        self.h2d_sync_wait_s = 0.0
        self.cos_img: torch.Tensor | None = None
        self.sin_img: torch.Tensor | None = None
        self.rot_cache_key: tuple[int, int, str] | None = None


def _layer_uses_pool_triton(ctx: _QwenRunCtx, call: int, layer_idx: int) -> bool:
    if ctx.slot_pool is None:
        return False
    if ctx.supply_mode not in ("async_h2d_int8", "async_h2d_bf16", "resident"):
        return False
    if ctx.schedule.retired_refs_for_call(call):
        return False
    specs = ctx.schedule.cached_refs_for_call(call, layer_idx)
    return bool(specs) and all(kind == "cross" for _, kind, _ in specs)


def _per_ref_block_forward_sca(
    block: Any,
    layer_idx: int,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ctx: _QwenRunCtx,
    *,
    attention_mask: torch.Tensor | None = None,
    modulate_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one Qwen block computing ``[noisy, fresh_refs...]`` and splicing cached Pre-RoPE refs."""
    call = ctx.call
    step = call // ctx.schedule.branches
    branch = call % ctx.schedule.branches
    assert ctx.group_sizes is not None
    group_sizes = ctx.group_sizes
    retired = ctx.schedule.retired_refs_for_call(call)
    fresh_refs = ctx.schedule.fresh_refs_for_call(call, layer_idx)
    attn = block.attn
    heads = attn.heads
    n_text = int(encoder_hidden_states.shape[1])
    n_out = int(group_sizes[0])
    n_refs = len(group_sizes) - 1
    fresh_set = set(int(k) for k in fresh_refs)
    sorted_fresh = tuple(sorted(fresh_set))

    offsets: list[tuple[int, int]] = []
    pos = 0
    for sz in group_sizes:
        offsets.append((pos, pos + int(sz)))
        pos += int(sz)

    active_slices = [offsets[0]] + [offsets[k + 1] for k in sorted_fresh]
    if len(active_slices) == 1:
        s0, e0 = active_slices[0]
        active = hidden_states[:, s0:e0]
        image_index = None if modulate_index is None else modulate_index[:, s0:e0]
    else:
        active = torch.cat([hidden_states[:, s:e] for s, e in active_slices], dim=1)
        image_index = (
            None if modulate_index is None else torch.cat([modulate_index[:, s:e] for s, e in active_slices], dim=1)
        )

    img_mod_params = block.img_mod(temb)
    txt_temb = torch.chunk(temb, 2, dim=0)[0] if block.zero_cond_t else temb
    txt_mod_params = block.txt_mod(txt_temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    image_norm, image_gate1 = block._modulate(block.img_norm1(active), img_mod1, image_index)
    text_norm, text_gate1 = block._modulate(block.txt_norm1(encoder_hidden_states), txt_mod1)

    image_q = attn.to_q(image_norm).unflatten(-1, (heads, -1))
    image_k = attn.to_k(image_norm).unflatten(-1, (heads, -1))
    image_v = attn.to_v(image_norm).unflatten(-1, (heads, -1))
    text_q = attn.add_q_proj(text_norm).unflatten(-1, (heads, -1))
    text_k = attn.add_k_proj(text_norm).unflatten(-1, (heads, -1))
    text_v = attn.add_v_proj(text_norm).unflatten(-1, (heads, -1))

    if attn.norm_q is not None:
        image_q = attn.norm_q(image_q)
    if attn.norm_k is not None:
        image_k = attn.norm_k(image_k)
    if attn.norm_added_q is not None:
        text_q = attn.norm_added_q(text_q)
    if attn.norm_added_k is not None:
        text_k = attn.norm_added_k(text_k)

    # Capture Pre-RoPE for any fresh ref when needed (drift/within/capture) before rotating
    pre_cursor = n_out
    need_drift = (
        ctx.drift_reference_bank is not None
        and branch == 0
        and step in ctx.drift_probe_steps
        and layer_idx in PROBE_DRIFT_LAYERS
    )
    need_cross = ctx.capture_bank is not None and call in ctx.capture_calls
    within_needed = set(ctx.schedule.within_capture_refs_for_call(call))
    if step in ctx.proactive_within_capture_steps:
        within_needed.update(fresh_refs)
    for k in sorted_fresh:
        sz = int(group_sizes[k + 1])
        kk_pre = image_k[:, pre_cursor : pre_cursor + sz]
        vv_raw = image_v[:, pre_cursor : pre_cursor + sz]
        if need_cross and ctx.capture_bank is not None:
            ctx.capture_bank.put_from_device(call, layer_idx, k, kk_pre, vv_raw, copy_stream=ctx.capture_stream)
        if k in within_needed:
            ctx.within_bank.put_from_device(call, layer_idx, k, kk_pre, vv_raw, copy_stream=None)
            ctx.actual_within_anchor_captures_set.add((int(step), int(branch), int(k)))
        if need_drift and ctx.drift_reference_bank is not None:
            ref_entry = ctx.drift_reference_bank.entries.get((call, layer_idx, k))
            if ref_entry is not None:
                ctx.drift_records.append(
                    {"step": step, "layer": layer_idx, "ref_idx": k, **_compute_kv_pair_drift(kk_pre, vv_raw, ref_entry)}
                )
        if (
            ctx.capture_sketch_bank is not None
            and branch == 0
            and step == ctx.capture_sketch_bank.probe_step
            and layer_idx in ctx.capture_sketch_bank.probe_layers
        ):
            ctx.capture_sketch_bank.put_from_device(layer_idx, k, kk_pre)
        if (
            ctx.online_observer is not None
            and branch == 0
            and step == ctx.online_observer.probe_step
            and layer_idx in ctx.online_observer.probe_layers
        ):
            ctx.online_observer.observe_layer(layer_idx, k, kk_pre)
        pre_cursor += sz

    assert image_rotary_emb is not None
    image_freqs, text_freqs = image_rotary_emb
    if ctx.cos_img is None or ctx.sin_img is None:
        ctx.cos_img, ctx.sin_img = freqs_cis_to_cos_sin(image_freqs)

    if len(active_slices) == 1:
        s0, e0 = active_slices[0]
        active_freqs = image_freqs[s0:e0]
    else:
        active_freqs = torch.cat([image_freqs[s:e] for s, e in active_slices], dim=0)

    image_q = _rotate_qwen(image_q, active_freqs)
    image_k = _rotate_qwen(image_k, active_freqs)
    text_q = _rotate_qwen(text_q, text_freqs)
    text_k = _rotate_qwen(text_k, text_freqs)

    noisy_k = image_k[:, :n_out]
    noisy_v = image_v[:, :n_out]
    fresh_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    cursor = n_out
    for k in sorted_fresh:
        sz = int(group_sizes[k + 1])
        fresh_kv[k] = (image_k[:, cursor : cursor + sz], image_v[:, cursor : cursor + sz])
        cursor += sz

    cached_specs = ctx.schedule.cached_refs_for_call(call, layer_idx)
    use_pool_triton = _layer_uses_pool_triton(ctx, call, layer_idx)
    need_attn_probe = ctx.measure_noisy_to_ref_attn and branch == 0 and layer_idx in PROBE_ATTN_LAYERS

    if use_pool_triton:
        assert ctx.slot_pool is not None
        assert ctx.cos_img is not None and ctx.sin_img is not None

        # Prefetch next layer (l + 1) asynchronously into BoundedPinnedRingBuffer while assembling layer l
        next_l = layer_idx + 1
        if (
            ctx.ring_buf is not None
            and ctx.cross_bank is not None
            and next_l < ctx.cross_bank.n_layers
            and _layer_uses_pool_triton(ctx, call, next_l)
        ):
            next_cached = ctx.schedule.cached_refs_for_call(call, next_l)
            for ref_k, kind, src_call in next_cached:
                if kind == "cross":
                    pkey = (src_call, next_l, ref_k)
                    if pkey in ctx.cross_bank.entries:
                        ctx.ring_buf.prefetch(pkey, ctx.cross_bank.entries[pkey])

        slot_id = ctx.slot_pool.acquire((call, layer_idx), reader_count=1)
        try:
            total_seq = n_text + sum(int(g) for g in group_sizes)
            k_buf_full, v_buf_full = ctx.slot_pool.get_buffers(slot_id)
            k_buf = k_buf_full[:, :total_seq]
            v_buf = v_buf_full[:, :total_seq]
            k_buf[:, :n_text].copy_(text_k)
            v_buf[:, :n_text].copy_(text_v)
            k_buf[:, n_text : n_text + n_out].copy_(noisy_k)
            v_buf[:, n_text : n_text + n_out].copy_(noisy_v)

            for k in sorted_fresh:
                sk, ek = offsets[k + 1]
                fk, fv = fresh_kv[k]
                k_buf[:, n_text + sk : n_text + ek].copy_(fk)
                v_buf[:, n_text + sk : n_text + ek].copy_(fv)

            for ref_k, kind, src_call in cached_specs:
                orig_step = int(src_call) // ctx.schedule.branches
                if kind == "within":
                    ctx.actual_within_origins_read.add(orig_step)
                elif kind == "cross":
                    ctx.actual_cross_origins_read.add(orig_step)
                sk, ek = offsets[ref_k + 1]
                if ctx.supply_mode == "resident":
                    rkey = (src_call, layer_idx, ref_k)
                    dev_payload = ctx.resident_gpu_bank[rkey]
                    if isinstance(dev_payload, PreRopeInt8KV):
                        triton_int8_dequant_rope_k_and_v_scatter(
                            dev_payload.k_int8,
                            dev_payload.k_scale,
                            dev_payload.v_int8,
                            dev_payload.v_scale,
                            ctx.cos_img,
                            ctx.sin_img,
                            k_buf,
                            v_buf,
                            layout="qwen",
                            group_size=dev_payload.group_size,
                            dst_offset=n_text + sk,
                            rope_offset=sk,
                            use_triton=ctx.use_triton,
                        )
                    else:
                        dk, dv = dev_payload
                        triton_bf16_rope_k_and_v_scatter(
                            dk,
                            dv,
                            ctx.cos_img,
                            ctx.sin_img,
                            k_buf,
                            v_buf,
                            layout="qwen",
                            dst_offset=n_text + sk,
                            rope_offset=sk,
                            use_triton=ctx.use_triton,
                        )
                else:
                    assert ctx.ring_buf is not None and ctx.cross_bank is not None
                    pkey = (src_call, layer_idx, ref_k)
                    wt0 = time.perf_counter()
                    _, dev_payload = ctx.ring_buf.wait_ready(pkey, fallback_payload=ctx.cross_bank.entries[pkey])
                    ctx.h2d_sync_wait_s += time.perf_counter() - wt0
                    if isinstance(dev_payload, PreRopeInt8KV):
                        triton_int8_dequant_rope_k_and_v_scatter(
                            dev_payload.k_int8,
                            dev_payload.k_scale,
                            dev_payload.v_int8,
                            dev_payload.v_scale,
                            ctx.cos_img,
                            ctx.sin_img,
                            k_buf,
                            v_buf,
                            layout="qwen",
                            group_size=dev_payload.group_size,
                            dst_offset=n_text + sk,
                            rope_offset=sk,
                            use_triton=ctx.use_triton,
                        )
                    else:
                        dk, dv = dev_payload
                        triton_bf16_rope_k_and_v_scatter(
                            dk,
                            dv,
                            ctx.cos_img,
                            ctx.sin_img,
                            k_buf,
                            v_buf,
                            layout="qwen",
                            dst_offset=n_text + sk,
                            rope_offset=sk,
                            use_triton=ctx.use_triton,
                        )
                    ctx.ring_buf.release(pkey)

            if need_attn_probe:
                ref_slices = {k: (n_text + offsets[k + 1][0], n_text + offsets[k + 1][1]) for k in range(n_refs)}
                masses = _measure_noisy_to_ref_attn_mass(image_q[:, :n_out], k_buf, ref_slices)
                ctx.attn_mass_records.append({"step": step, "layer": layer_idx, "masses": masses})

            query = torch.cat([text_q, image_q], dim=1)
            out = native.dispatch_attention_fn(
                query,
                k_buf,
                v_buf,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=getattr(attn.processor, "_attention_backend", None),
                parallel_config=getattr(attn.processor, "_parallel_config", None),
            )
        finally:
            ctx.slot_pool.release_reader(slot_id)
    else:
        # Unfused PyTorch sync H2D (or within_bank BF16 or retired-ref path)
        k_parts = [text_k, noisy_k]
        v_parts = [text_v, noisy_v]
        key_slices: dict[int, tuple[int, int]] = {}
        key_pos = n_text + n_out
        cached_map = {ref_k: (kind, src_call) for ref_k, kind, src_call in cached_specs}
        for k in range(n_refs):
            if k in retired:
                continue
            if k in fresh_kv:
                rk, rv = fresh_kv[k]
            else:
                kind, src_call = cached_map[k]
                orig_step = int(src_call) // ctx.schedule.branches
                if kind == "within":
                    ctx.actual_within_origins_read.add(orig_step)
                elif kind == "cross":
                    ctx.actual_cross_origins_read.add(orig_step)
                bank = ctx.cross_bank if kind == "cross" else ctx.within_bank
                assert bank is not None
                entry = bank.entries[(src_call, layer_idx, k)]
                sk, ek = offsets[k + 1]
                if kind == "within":
                    k_pre, rv = entry
                    rk = _rotate_qwen(k_pre.to(device=hidden_states.device, dtype=hidden_states.dtype), image_freqs[sk:ek])
                else:
                    t_w0 = time.perf_counter()
                    if isinstance(entry, PreRopeInt8KV):
                        dev_p = entry.to(hidden_states.device, non_blocking=False)
                        ctx.h2d_bytes += entry.compressed_bytes
                        from .fused_int8_rope import dequantize_grouped_int8

                        k_pre = dequantize_grouped_int8(dev_p.k_int8, dev_p.k_scale, out_dtype=hidden_states.dtype)
                        rv = dequantize_grouped_int8(dev_p.v_int8, dev_p.v_scale, out_dtype=hidden_states.dtype)
                    else:
                        k_cpu, v_cpu = entry
                        k_pre = k_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)
                        rv = v_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)
                        ctx.h2d_bytes += int(k_cpu.numel() * 2 + v_cpu.numel() * 2)
                    if hidden_states.device.type == "cuda":
                        torch.cuda.synchronize(hidden_states.device)
                    ctx.h2d_sync_wait_s += time.perf_counter() - t_w0
                    rk = _rotate_qwen(k_pre, image_freqs[sk:ek])
            seg_len = int(rk.shape[1])
            key_slices[k] = (key_pos, key_pos + seg_len)
            key_pos += seg_len
            k_parts.append(rk)
            v_parts.append(rv)

        query = torch.cat([text_q, image_q], dim=1)
        key = torch.cat(k_parts, dim=1)
        value = torch.cat(v_parts, dim=1)
        if need_attn_probe:
            masses = _measure_noisy_to_ref_attn_mass(image_q[:, :n_out], key, key_slices)
            ctx.attn_mass_records.append({"step": step, "layer": layer_idx, "masses": masses})
        eff_attention_mask = attention_mask
        full_kv_seq = n_text + sum(int(g) for g in group_sizes)
        if eff_attention_mask is not None and retired and int(eff_attention_mask.shape[-1]) == full_kv_seq:
            mask_parts = [eff_attention_mask[..., : n_text + n_out]]
            for k in range(n_refs):
                if k not in retired:
                    sk, ek = offsets[k + 1]
                    mask_parts.append(eff_attention_mask[..., n_text + sk : n_text + ek])
            eff_attention_mask = torch.cat(mask_parts, dim=-1)
        out = native.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=eff_attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=getattr(attn.processor, "_attention_backend", None),
            parallel_config=getattr(attn.processor, "_parallel_config", None),
        )

    out = out.flatten(2, 3).to(image_q.dtype)
    text_out, image_out = out[:, :n_text], out[:, n_text:]
    text_out = attn.to_add_out(text_out.contiguous())
    image_out = attn.to_out[0](image_out.contiguous())
    if len(attn.to_out) > 1:
        image_out = attn.to_out[1](image_out)

    active = active + image_gate1 * image_out
    encoder = encoder_hidden_states + text_gate1 * text_out

    image_norm2, image_gate2 = block._modulate(block.img_norm2(active), img_mod2, image_index)
    nctrl = ctx.noisy_ffn_ctrl
    sigma_val = float(ctx.sigmas[-1]) if ctx.sigmas else 0.0
    if nctrl is not None and not nctrl.profiling and nctrl.should_skip(step, branch, layer_idx):
        ffn_row_macs = ctx.ffn_row_macs_by_layer.get(layer_idx)
        if ffn_row_macs is None:
            ffn_row_macs = sum(
                int(m.in_features) * int(m.out_features)
                for m in block.img_mlp.modules()
                if isinstance(m, torch.nn.Linear)
            )
            ctx.ffn_row_macs_by_layer[layer_idx] = ffn_row_macs
        if int(active.shape[1]) == n_out:
            noisy_ffn = nctrl.reconstruct(
                branch,
                layer_idx,
                sigma_val,
                whole_mlp_bypassed=True,
                n_rows=n_out,
                ffn_row_macs=ffn_row_macs,
                step_idx=step,
            )
            active = active + image_gate2 * noisy_ffn
        else:
            noisy_ffn = nctrl.reconstruct(
                branch,
                layer_idx,
                sigma_val,
                whole_mlp_bypassed=False,
                n_rows=n_out,
                ffn_row_macs=ffn_row_macs,
                step_idx=step,
            )
            fresh_ffn = block.img_mlp(image_norm2[:, n_out:])
            active = active + image_gate2 * torch.cat([noisy_ffn, fresh_ffn], dim=1)
    else:
        ffn_out = block.img_mlp(image_norm2)
        if nctrl is not None:
            if nctrl.profiling:
                nctrl.profile_observe(step, branch, layer_idx, sigma_val, ffn_out[:, :n_out])
            elif nctrl.should_observe(step, branch, layer_idx):
                nctrl.record_anchor(branch, layer_idx, sigma_val, ffn_out[:, :n_out])
        active = active + image_gate2 * ffn_out
    text_norm2, text_gate2 = block._modulate(block.txt_norm2(encoder), txt_mod2)
    encoder = encoder + text_gate2 * block.txt_mlp(text_norm2)

    if active.dtype == torch.float16:
        active = active.clip(-65504, 65504)
    if encoder.dtype == torch.float16:
        encoder = encoder.clip(-65504, 65504)

    result = hidden_states.clone()
    if len(active_slices) == 1:
        s0, e0 = active_slices[0]
        result[:, s0:e0] = active
    else:
        cursor = 0
        for s, e in active_slices:
            sz = e - s
            result[:, s:e] = active[:, cursor : cursor + sz]
            cursor += sz
    return encoder, result


class PerRefQwenSCARuntime:
    """Zero-offload Qwen-Image-Edit-2509 runtime supporting C1+C2-ViT and Pre-RoPE 4-tier C3 supply."""

    def __init__(self, pipe: QwenImageEditPlusPipeline, *, height: int = 512, width: int = 512, cfg: float = 4.0) -> None:
        self.pipe = pipe
        self.model = pipe.transformer
        self.blocks = list(self.model.transformer_blocks)
        self.n_layers = len(self.blocks)
        self.height = int(height)
        self.width = int(width)
        self.cfg = float(cfg)
        self._active_ctx: _QwenRunCtx | None = None

    def _prepare_gpu_resident_bank(
        self,
        cross_bank: PreRopeQwenKVBank | None,
        schedule: ArmSchedule,
        device: torch.device,
    ) -> tuple[dict[tuple[int, int, int], Any], str, int, bool]:
        if cross_bank is None or not cross_bank.entries:
            return {}, "none", 0, True
        needed_calls = set(schedule.cross_calls_needed())
        if not needed_calls:
            return {}, "none", 0, True

        needed_items = [(k, v) for k, v in cross_bank.entries.items() if k[0] in needed_calls]
        total_bytes = sum(
            v.compressed_bytes if isinstance(v, PreRopeInt8KV) else (v[0].numel() * 2 + v[1].numel() * 2)
            for _, v in needed_items
        )
        free_bytes = 0
        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
        # Require >= 6 GiB activation/SDPA headroom
        if device.type == "cpu" or free_bytes >= total_bytes + 6 * (1024**3):
            gpu_bank = {
                k: (v.to(device) if isinstance(v, PreRopeInt8KV) else (v[0].to(device), v[1].to(device)))
                for k, v in needed_items
            }
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return gpu_bank, "full_gpu_resident", int(total_bytes), True

        # Exact single-step staging when full multi-step bank > free VRAM - 6 GiB headroom;
        # staging happens per call in on_pre_forward and is excluded from resident_compute_s.
        return {}, "step_staged_compute_bound", int(total_bytes), False

    @contextlib.contextmanager
    def _installed(self, ctx: _QwenRunCtx):
        saved_blocks = []
        saved_procs = []

        def on_pre_forward(_m, _args, kwargs):
            groups = image_groups(kwargs["img_shapes"])
            if ctx.group_sizes is None:
                ctx.group_sizes = groups
                if ctx.capture_bank is not None:
                    ctx.capture_bank.group_sizes = list(groups)
                    ctx.capture_bank.n_layers = self.n_layers
                    ctx.capture_bank.capture_calls = tuple(sorted(ctx.capture_calls))
                ctx.within_bank.group_sizes = list(groups)
                ctx.within_bank.n_layers = self.n_layers
            ctx.call += 1
            call = ctx.call
            ctx.n_text = int(kwargs["encoder_hidden_states"].shape[1])
            sigma = float(kwargs["timestep"].flatten()[0])
            ctx.sigmas.append(sigma)
            if ctx.capture_bank is not None:
                ctx.capture_bank.sigmas.append(sigma)

            # Exact MAC accounting across per-layer recompute and per-step retirement
            kv_refs = ctx.schedule.active_kv_refs_for_call(call)
            all_refs = tuple(range(ctx.schedule.n_refs))
            key_n = (ctx.n_text, all_refs, all_refs)
            if key_n not in ctx.mac_cache:
                ctx.mac_cache[key_n] = per_ref_qwen_call_macs(self.model, groups, all_refs, ctx.n_text)
            ctx.theoretical_native += int(ctx.mac_cache[key_n]["total"])

            if not ctx.schedule.recompute_layers and not ctx.schedule.retire_steps_by_ref:
                fresh_refs = ctx.schedule.fresh_refs_for_call(call)
                key_m = (ctx.n_text, fresh_refs, kv_refs)
                if key_m not in ctx.mac_cache:
                    ctx.mac_cache[key_m] = per_ref_qwen_call_macs(self.model, groups, fresh_refs, ctx.n_text)
                ctx.theoretical_method += int(ctx.mac_cache[key_m]["total"])
            else:
                call_macs = 0
                for layer_i in range(self.n_layers):
                    layer_fresh = ctx.schedule.fresh_refs_for_call(call, layer_i)
                    key_l = (ctx.n_text, layer_fresh, kv_refs)
                    if key_l not in ctx.mac_cache:
                        ctx.mac_cache[key_l] = per_ref_qwen_call_macs(
                            self.model, groups, layer_fresh, ctx.n_text, active_kv_refs=kv_refs
                        )
                    info_l = ctx.mac_cache[key_l]
                    if layer_i == 0:
                        call_macs += int(info_l["root_linear"])
                    call_macs += int(info_l["per_block_total"])
                ctx.theoretical_method += call_macs

            cached_specs = ctx.schedule.cached_refs_for_call(call)
            dev = kwargs["hidden_states"].device

            # Step-staged resident compute-bound fallback when full bank > free VRAM
            if (
                cached_specs
                and ctx.supply_mode == "resident"
                and ctx.resident_mode == "step_staged_compute_bound"
                and ctx.cross_bank is not None
            ):
                t_st0 = time.perf_counter()
                ctx.resident_gpu_bank.clear()
                for ref_k, kind, src_call in cached_specs:
                    if kind != "cross":
                        continue
                    for layer_i in range(self.n_layers):
                        rkey = (src_call, layer_i, ref_k)
                        if rkey in ctx.cross_bank.entries:
                            val = ctx.cross_bank.entries[rkey]
                            ctx.resident_gpu_bank[rkey] = (
                                val.to(dev) if isinstance(val, PreRopeInt8KV) else (val[0].to(dev), val[1].to(dev))
                            )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ctx.resident_staging_excluded_s += time.perf_counter() - t_st0

            # Lazy-init LastReaderSlotPool + BoundedPinnedRingBuffer on first reuse call
            if cached_specs and ctx.supply_mode in ("async_h2d_int8", "async_h2d_bf16", "resident"):
                cur_total_seq = ctx.n_text + sum(groups)
                pool_seq = max(ctx.n_text, ctx.max_n_text) + sum(groups)
                heads = int(self.model.inner_dim) // int(self.model.config.attention_head_dim)
                head_dim = int(self.model.config.attention_head_dim)
                if ctx.slot_pool is None or int(ctx.slot_pool.slot_shape[1]) < cur_total_seq:
                    ctx.slot_pool = LastReaderSlotPool(
                        (1, pool_seq, heads, head_dim), n_slots=2, dtype=torch.bfloat16, device=dev
                    )
                if ctx.ring_buf is None and ctx.supply_mode in ("async_h2d_int8", "async_h2d_bf16"):
                    max_ref_tok = max(groups[1:])
                    ctx.ring_buf = BoundedPinnedRingBuffer(
                        max_tokens=max_ref_tok,
                        heads=heads,
                        head_dim=head_dim,
                        mode="int8" if ctx.supply_mode == "async_h2d_int8" else "bf16",
                        group_size=32,
                        n_slots=max(8, 2 * max(ctx.schedule.n_refs, len(cached_specs)) + 2),
                        device=dev,
                        packed_int8=ctx.packed_int8,
                    )
                if ctx.ring_buf is not None and ctx.cross_bank is not None and _layer_uses_pool_triton(ctx, call, 0):
                    first_cached = ctx.schedule.cached_refs_for_call(call, 0)
                    for ref_k, kind, src_call in first_cached:
                        if kind == "cross":
                            pkey = (src_call, 0, ref_k)
                            if pkey in ctx.cross_bank.entries:
                                ctx.ring_buf.prefetch(pkey, ctx.cross_bank.entries[pkey])

        def on_post_forward(_m, _args, _out):
            if ctx.ring_buf is not None:
                ctx.ring_buf.release_all()

        def make_block_forward(layer_idx: int, orig_fn: Any):
            def forward(
                module,
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                temb,
                image_rotary_emb=None,
                joint_attention_kwargs=None,
                modulate_index=None,
            ):
                call = ctx.call
                step = call // ctx.schedule.branches
                branch = call % ctx.schedule.branches
                retired = ctx.schedule.retired_refs_for_call(call)
                fresh_refs = ctx.schedule.fresh_refs_for_call(call, layer_idx)
                nctrl = ctx.noisy_ffn_ctrl
                need_ffn_hook = nctrl is not None and (
                    nctrl.profiling
                    or nctrl.should_observe(step, branch, layer_idx)
                    or nctrl.should_skip(step, branch, layer_idx)
                )
                if not retired and len(fresh_refs) == ctx.schedule.n_refs and not need_ffn_hook:
                    return orig_fn(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_hidden_states_mask=encoder_hidden_states_mask,
                        temb=temb,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                        modulate_index=modulate_index,
                    )
                mask = (joint_attention_kwargs or {}).get("attention_mask")
                return _per_ref_block_forward_sca(
                    module,
                    layer_idx,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb,
                    ctx,
                    attention_mask=mask,
                    modulate_index=modulate_index,
                )

            return forward

        for idx, block in enumerate(self.blocks):
            saved_blocks.append((block, block.forward))
            block.forward = types.MethodType(make_block_forward(idx, block.forward), block)
            orig_proc = block.attn.processor
            saved_procs.append((block, orig_proc))
            block.attn.processor = _QwenPreRoPECaptureProcessor(idx, orig_proc, ctx)

        pre_h = self.model.register_forward_pre_hook(on_pre_forward, with_kwargs=True)
        post_h = self.model.register_forward_hook(on_post_forward)
        self._active_ctx = ctx
        try:
            yield
        finally:
            self._active_ctx = None
            post_h.remove()
            pre_h.remove()
            for block, orig_fn in saved_blocks:
                block.forward = orig_fn
            for block, orig_proc in saved_procs:
                block.attn.processor = orig_proc

    @torch.no_grad()
    def generate(
        self,
        images: list[Image.Image],
        prompt: str,
        *,
        image_hashes: list[str] | None = None,
        schedule: ArmSchedule,
        supply_mode: SupplyMode = "native",
        seed: int = 0,
        negative_prompt: str = "",
        cross_bank: PreRopeQwenKVBank | None = None,
        capture_cross_calls: set[int] | tuple[int, ...] | None = None,
        capture_dtype: Literal["bf16", "int8"] = "int8",
        frontend_cache: QwenZeroDriftFrontendCache | None = None,
        use_c1_cache: bool = False,
        use_c2_vit_cache: bool = False,
        populate_frontend_cache: bool = False,
        velocity_tracker: CFGVelocityTracker | None = None,
        skip_denoise: bool = False,
        drift_reference_bank: PreRopeQwenKVBank | None = None,
        drift_probe_steps: tuple[int, ...] = (),
        measure_noisy_to_ref_attn: bool = False,
        packed_int8: bool = False,
        capture_sketch_step: int | None = None,
        capture_sketch_layers: tuple[int, ...] = (0, 15, 30, 45),
        capture_sketch_pool_stride: int = 4,
        online_observer: GpuOnlineDriftObserver | None = None,
        online_anchor_banks: list[PreRopeQwenKVBank] | None = None,
        uninstrumented: bool = False,
        noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
        late_cfg_cfg: LateCFGExtrapolationConfig | None = None,
        height: int | None = None,
        width: int | None = None,
        preserve_native_ref_res: bool = False,
    ) -> tuple[Image.Image | None, PreRopeQwenKVBank | None, dict[str, Any]]:
        """Execute one full zero-offload Qwen request with stage timing, C1+C2-ViT, and C3 Pre-RoPE supply."""
        from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as qwen_mod
        from diffusers.utils.torch_utils import randn_tensor
        from .native_resolution import align_native_wh, resolve_native_canvas

        dev = self.pipe._execution_device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        hashes = list(image_hashes) if image_hashes is not None else [rgb_sha256(im) for im in images]
        vae_area = self.height * self.width
        multiple_of = self.pipe.vae_scale_factor * 2
        if preserve_native_ref_res:
            nat_w, nat_h = resolve_native_canvas(images, multiple_of=32, max_area=None)
            eff_w = int(width) if width is not None else int(nat_w)
            eff_h = int(height) if height is not None else int(nat_h)
            width_aligned = max(multiple_of, (eff_w // multiple_of) * multiple_of)
            height_aligned = max(multiple_of, (eff_h // multiple_of) * multiple_of)
        else:
            eff_w = int(width) if width is not None else int(self.width)
            eff_h = int(height) if height is not None else int(self.height)
            width_aligned = eff_w // multiple_of * multiple_of
            height_aligned = eff_h // multiple_of * multiple_of
            vae_area = eff_h * eff_w
        width = width_aligned
        height = height_aligned

        req_t0 = time.perf_counter()

        # --- Stage 1: Preprocess ---
        t_pre0 = time.perf_counter()
        condition_images: list[Image.Image] = []
        vae_image_sizes: list[tuple[int, int]] = []
        vae_c1_keys: list[int | tuple[Any, ...]] = []
        vae_tensors_to_encode: list[tuple[int, torch.Tensor]] = []
        for idx, img in enumerate(images):
            iw, ih = img.size
            cw, ch = _calculate_dimensions(qwen_mod.CONDITION_IMAGE_SIZE, iw / ih)
            if preserve_native_ref_res:
                vw, vh = align_native_wh(iw, ih, multiple_of=32, max_area=None)
                c1_key: int | tuple[Any, ...] = ("native", int(vw), int(vh))
            else:
                vw, vh = _calculate_dimensions(vae_area, iw / ih)
                c1_key = int(vae_area)
            condition_images.append(self.pipe.image_processor.resize(img, ch, cw))
            vae_image_sizes.append((vw, vh))
            vae_c1_keys.append(c1_key)
            if not (use_c1_cache and frontend_cache is not None and frontend_cache.get_c1(hashes[idx], c1_key) is not None):
                vae_tensors_to_encode.append((idx, self.pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2)))
        preprocess_s = time.perf_counter() - t_pre0

        # --- Stage 2: VLM Prompt Encoding (Zero-Drift C2-ViT + Full Native BF16 LM) ---
        vit_times: list[tuple[float, float]] = []
        llm_times: list[tuple[float, float]] = []

        def _llm_pre(_m, _args):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            _m._h20_t0 = time.perf_counter()
            if dev.type == "cuda":
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                _m._h20_ev0 = ev

        def _llm_post(_m, _args, _out):
            cuda_s = 0.0
            if dev.type == "cuda" and hasattr(_m, "_h20_ev0"):
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                torch.cuda.synchronize(dev)
                cuda_s = float(_m._h20_ev0.elapsed_time(ev1)) / 1000.0
            llm_times.append((time.perf_counter() - _m._h20_t0, cuda_s))

        lm = self.pipe.text_encoder.model.language_model
        h_lm_pre = lm.register_forward_pre_hook(_llm_pre)
        h_lm_post = lm.register_forward_hook(_llm_post)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_enc0 = time.perf_counter()
        do_true_cfg = self.cfg > 1.0 and negative_prompt is not None
        try:
            with install_vit_cache_hook(
                self.pipe.text_encoder.model.visual,
                frontend_cache if use_c2_vit_cache else None,
                active_image_hashes=hashes,
                populate=populate_frontend_cache,
                require_batch_exact=True,
                timer_callback=lambda w, c: vit_times.append((w, c)),
            ):
                prompt_embeds, prompt_embeds_mask = self.pipe.encode_prompt(
                    image=condition_images,
                    prompt=prompt,
                    device=dev,
                    num_images_per_prompt=1,
                    max_sequence_length=1024,
                )
                pos_llm_count = len(llm_times)
                if do_true_cfg:
                    negative_prompt_embeds, negative_prompt_embeds_mask = self.pipe.encode_prompt(
                        image=condition_images,
                        prompt=negative_prompt,
                        device=dev,
                        num_images_per_prompt=1,
                        max_sequence_length=1024,
                    )
                else:
                    negative_prompt_embeds, negative_prompt_embeds_mask = None, None
        finally:
            h_lm_pre.remove()
            h_lm_post.remove()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        encode_prompt_s = time.perf_counter() - t_enc0

        # --- Stage 3: C1 VAE Encode + Noise Latents ---
        t_vae0 = time.perf_counter()
        ev_vae0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        if ev_vae0 is not None:
            ev_vae0.record()
        num_channels_latents = self.model.config.in_channels // 4
        generator = torch.Generator("cpu").manual_seed(int(seed))
        dtype = prompt_embeds.dtype
        batch_size = 1

        if use_c1_cache and frontend_cache is not None:
            encoded_map: dict[int, torch.Tensor] = {}
            for idx, vae_t in vae_tensors_to_encode:
                img_t = vae_t.to(device=dev, dtype=dtype)
                lat = self.pipe._encode_vae_image(image=img_t, generator=generator)
                ih, iw = lat.shape[3:]
                packed = self.pipe._pack_latents(lat, batch_size, num_channels_latents, ih, iw)
                if populate_frontend_cache:
                    frontend_cache.put_c1(hashes[idx], vae_c1_keys[idx], packed)
                encoded_map[idx] = packed
            all_packed: list[torch.Tensor] = []
            for idx in range(len(images)):
                if idx in encoded_map:
                    all_packed.append(encoded_map[idx])
                else:
                    c1_kp: Any = vae_c1_keys[idx] if isinstance(vae_c1_keys[idx], tuple) else int(vae_c1_keys[idx])
                    cached_lat = frontend_cache._c1[(hashes[idx], c1_kp)]
                    all_packed.append(cached_lat.to(device=dev, dtype=dtype, non_blocking=True))
            image_latents = torch.cat(all_packed, dim=1)
            lat_h = 2 * (int(height) // (self.pipe.vae_scale_factor * 2))
            lat_w = 2 * (int(width) // (self.pipe.vae_scale_factor * 2))
            latents = randn_tensor(
                (batch_size, 1, num_channels_latents, lat_h, lat_w), generator=generator, device=dev, dtype=dtype
            )
            latents = self.pipe._pack_latents(latents, batch_size, num_channels_latents, lat_h, lat_w)
        else:
            vae_tensors = [t for _, t in vae_tensors_to_encode]
            latents, image_latents = self.pipe.prepare_latents(
                vae_tensors, batch_size, num_channels_latents, height, width, dtype, dev, generator, None
            )
            if populate_frontend_cache and frontend_cache is not None:
                offset = 0
                for idx, (vw, vh) in enumerate(vae_image_sizes):
                    ntok = (vw // 16) * (vh // 16)
                    frontend_cache.put_c1(hashes[idx], vae_c1_keys[idx], image_latents[:, offset : offset + ntok, :])
                    offset += ntok

        vae_encode_cuda_s = 0.0
        if ev_vae0 is not None:
            ev_vae1 = torch.cuda.Event(enable_timing=True)
            ev_vae1.record()
            torch.cuda.synchronize(dev)
            vae_encode_cuda_s = float(ev_vae0.elapsed_time(ev_vae1)) / 1000.0
        vae_encode_s = time.perf_counter() - t_vae0

        # --- Stage 4: Scheduler Prep ---
        img_shapes = [
            [
                (1, height // self.pipe.vae_scale_factor // 2, width // self.pipe.vae_scale_factor // 2),
                *[(1, vh // self.pipe.vae_scale_factor // 2, vw // self.pipe.vae_scale_factor // 2) for vw, vh in vae_image_sizes],
            ]
        ]
        sigmas = np.linspace(1.0, 1.0 / schedule.steps, schedule.steps)
        mu = qwen_mod.calculate_shift(
            latents.shape[1],
            self.pipe.scheduler.config.get("base_image_seq_len", 256),
            self.pipe.scheduler.config.get("max_image_seq_len", 4096),
            self.pipe.scheduler.config.get("base_shift", 0.5),
            self.pipe.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, _ = qwen_mod.retrieve_timesteps(self.pipe.scheduler, schedule.steps, dev, sigmas=sigmas, mu=mu)
        self.pipe._num_timesteps = len(timesteps)

        frontend_s = time.perf_counter() - req_t0

        if skip_denoise:
            total_s = time.perf_counter() - req_t0
            pe_cpu = prompt_embeds.detach().cpu()
            neg_cpu = negative_prompt_embeds.detach().cpu() if negative_prompt_embeds is not None else None
            lat_cpu = image_latents.detach().cpu()
            return None, None, {
                "prompt_embeds": pe_cpu,
                "negative_prompt_embeds": neg_cpu,
                "image_latents": lat_cpu,
                "prompt_embeds_cpu": pe_cpu,
                "negative_prompt_embeds_cpu": neg_cpu,
                "image_latents_cpu": lat_cpu,
                "timings": {
                    "preprocess_s": preprocess_s,
                    "vit_s": sum(w for w, _ in vit_times),
                    "vit_cuda_s": sum(c for _, c in vit_times),
                    "vlm_llm_s": sum(w for w, _ in llm_times),
                    "vlm_llm_pos_s": sum(w for w, _ in llm_times[:pos_llm_count]),
                    "vlm_llm_neg_s": sum(w for w, _ in llm_times[pos_llm_count:]),
                    "encode_prompt_s": encode_prompt_s,
                    "vae_encode_s": vae_encode_s,
                    "vae_encode_cuda_s": vae_encode_cuda_s,
                    "frontend_s": frontend_s,
                    "denoise_s": 0.0,
                    "vae_decode_s": 0.0,
                    "total_request_s": total_s,
                },
                "frontend_cache": frontend_cache.stats() if frontend_cache is not None else {},
            }

        # --- Stage 5: Denoising Loop ---
        capture_calls = frozenset(capture_cross_calls) if capture_cross_calls is not None else frozenset()
        capture_bank = (
            PreRopeQwenKVBank(
                payload_dtype=capture_dtype,
                group_size=32,
                pin_memory=(dev.type == "cuda"),
                packed_int8=bool(packed_int8),
                ref_sha_by_k={k: str(hashes[k]) for k in range(len(images))},
                source_ref_hashes=tuple(str(h) for h in hashes),
                bank_version=compute_bank_version(hashes, tuple(sorted(capture_calls)), capture_dtype),
            )
            if capture_calls
            else None
        )
        capture_stream = torch.cuda.Stream(device=dev, priority=-1) if (capture_calls and dev.type == "cuda") else None
        eff_capture_sketch_step = capture_sketch_step
        eff_capture_sketch_layers = tuple(int(l) for l in capture_sketch_layers)
        eff_capture_sketch_stride = int(capture_sketch_pool_stride)
        if eff_capture_sketch_step is None and online_observer is not None:
            if online_observer.cfg.mode == "within" and not online_observer.sketch_banks:
                eff_capture_sketch_step = 0
                eff_capture_sketch_layers = tuple(sorted(online_observer.probe_layers))
                eff_capture_sketch_stride = int(online_observer.cfg.pool_stride)
            elif online_observer.cfg.mode == "cross" and capture_calls:
                eff_capture_sketch_step = int(online_observer.probe_step)
                eff_capture_sketch_layers = tuple(sorted(online_observer.probe_layers))
                eff_capture_sketch_stride = int(online_observer.cfg.pool_stride)

        capture_sketch_bank = (
            GpuSketchBank(
                probe_step=int(eff_capture_sketch_step),
                probe_layers=eff_capture_sketch_layers,
                pool_stride=eff_capture_sketch_stride,
                n_refs=len(images),
                ref_sha_by_k={k: str(hashes[k]) for k in range(len(images))},
                source_ref_hashes=tuple(str(h) for h in hashes),
            )
            if eff_capture_sketch_step is not None
            else None
        )
        if online_observer is not None and online_observer.cfg.mode == "within":
            if capture_sketch_bank is not None:
                if online_observer.sketch_banks:
                    online_observer.sketch_banks[0] = capture_sketch_bank
                else:
                    online_observer.sketch_banks.append(capture_sketch_bank)
            elif online_observer.sketch_banks:
                capture_sketch_bank = online_observer.sketch_banks[0]

        proactive_within_steps: frozenset[int] = frozenset()
        if online_observer is not None:
            ocfg = online_observer.cfg
            pstep = int(ocfg.probe_step)
            if ocfg.mode == "within":
                if int(ocfg.within_anchor_step) == pstep:
                    proactive_within_steps = frozenset({pstep})
            else:
                h_vals = [int(getattr(ocfg, "handoff_age", 0) or 0)]
                h_tier = getattr(ocfg, "handoff_age_by_tier", None)
                if h_tier:
                    h_vals.extend(int(x) for x in h_tier if x is not None)
                if any(h > 0 for h in h_vals):
                    cand_starts = [int(ocfg.reuse_start_cross)]
                    t_starts = getattr(ocfg, "tiered_start_steps", None)
                    if t_starts:
                        cand_starts.extend(int(x) for x in t_starts)
                    late25_s = 22 if int(schedule.steps) == TOTAL_STEPS else max(pstep + 1, (3 * int(schedule.steps)) // 4)
                    cand_starts.append(late25_s)
                    ocfg_refresh = {int(r) for r in (getattr(ocfg, "refresh_steps", ()) or ())}
                    if any(max(0, st - 1) == pstep or (st <= pstep and pstep in ocfg_refresh) for st in cand_starts):
                        proactive_within_steps = frozenset({pstep})

        if noisy_ffn_ctrl is not None:
            noisy_ffn_ctrl.reset_request()
        late_cfg_state = LateCFGExtrapolationState(late_cfg_cfg) if late_cfg_cfg is not None else None

        resident_gpu_bank: dict[tuple[int, int, int], Any] = {}
        resident_mode = "none"
        full_resident_required_bytes = 0
        full_resident_fits_hbm = True
        resident_preload_s = 0.0
        if not uninstrumented and supply_mode == "resident":
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_res0 = time.perf_counter()
            resident_gpu_bank, resident_mode, full_resident_required_bytes, full_resident_fits_hbm = (
                self._prepare_gpu_resident_bank(cross_bank, schedule, dev)
            )
            resident_preload_s = time.perf_counter() - t_res0

        ctx = _QwenRunCtx(
            schedule,
            supply_mode=supply_mode,
            cross_bank=cross_bank,
            capture_bank=capture_bank,
            capture_calls=capture_calls,
            resident_gpu_bank=resident_gpu_bank,
            resident_mode=resident_mode,
            full_resident_required_bytes=full_resident_required_bytes,
            full_resident_fits_hbm=full_resident_fits_hbm,
            capture_stream=capture_stream,
            use_triton=triton_available() and dev.type == "cuda",
            drift_reference_bank=drift_reference_bank,
            drift_probe_steps=drift_probe_steps,
            measure_noisy_to_ref_attn=measure_noisy_to_ref_attn,
            max_n_text=max(
                int(prompt_embeds.shape[1]),
                int(negative_prompt_embeds.shape[1]) if negative_prompt_embeds is not None else 0,
            ),
            packed_int8=bool(packed_int8),
            capture_sketch_bank=capture_sketch_bank,
            online_observer=online_observer,
            proactive_within_capture_steps=proactive_within_steps,
            noisy_ffn_ctrl=noisy_ffn_ctrl,
        )

        vel_hook = None
        if velocity_tracker is not None:
            velocity_tracker.reset()
            vel_hook = self.model.register_forward_hook(velocity_tracker.hook)

        self.pipe.scheduler.set_begin_index(0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ev_den0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        if ev_den0 is not None:
            ev_den0.record()
        t_den0 = time.perf_counter()

        online_decision: OnlineDecision | None = None
        try:
            with contextlib.nullcontext() if uninstrumented else self._installed(ctx):
                for step_i, t in enumerate(timesteps):
                    latent_model_input = torch.cat([latents, image_latents], dim=1)
                    timestep = t.expand(latents.shape[0]).to(latents.dtype)
                    with self.model.cache_context("cond"):
                        noise_pred = self.model(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=None,
                            encoder_hidden_states_mask=prompt_embeds_mask,
                            encoder_hidden_states=prompt_embeds,
                            img_shapes=img_shapes,
                            return_dict=False,
                        )[0]
                        noise_pred = noise_pred[:, : latents.size(1)]

                    if do_true_cfg:
                        if (
                            late_cfg_state is not None
                            and int(schedule.branches) == 2
                            and late_cfg_state.should_skip_step(step_i, len(timesteps))
                            and late_cfg_state.last_pos_vel is not None
                            and late_cfg_state.last_neg_vel is not None
                        ):
                            omitted_uncond_macs = 0
                            if not uninstrumented and ctx.group_sizes is not None:
                                ctx.call += 1
                                uncond_call = ctx.call
                                sig_val = float(ctx.sigmas[-1]) if ctx.sigmas else float((timestep / 1000).flatten()[0])
                                ctx.sigmas.append(sig_val)
                                if ctx.capture_bank is not None:
                                    ctx.capture_bank.sigmas.append(sig_val)
                                uncond_n_text = int(negative_prompt_embeds.shape[1])
                                all_refs = tuple(range(ctx.schedule.n_refs))
                                kv_refs = ctx.schedule.active_kv_refs_for_call(uncond_call)
                                key_n = (uncond_n_text, all_refs, all_refs)
                                if key_n not in ctx.mac_cache:
                                    ctx.mac_cache[key_n] = per_ref_qwen_call_macs(
                                        self.model, ctx.group_sizes, all_refs, uncond_n_text
                                    )
                                ctx.theoretical_native += int(ctx.mac_cache[key_n]["total"])
                                if not ctx.schedule.recompute_layers and not ctx.schedule.retire_steps_by_ref:
                                    fresh_refs = ctx.schedule.fresh_refs_for_call(uncond_call)
                                    key_m = (uncond_n_text, fresh_refs, kv_refs)
                                    if key_m not in ctx.mac_cache:
                                        ctx.mac_cache[key_m] = per_ref_qwen_call_macs(
                                            self.model, ctx.group_sizes, fresh_refs, uncond_n_text
                                        )
                                    omitted_uncond_macs = int(ctx.mac_cache[key_m]["total"])
                                else:
                                    for layer_i in range(self.n_layers):
                                        layer_fresh = ctx.schedule.fresh_refs_for_call(uncond_call, layer_i)
                                        key_l = (uncond_n_text, layer_fresh, kv_refs)
                                        if key_l not in ctx.mac_cache:
                                            ctx.mac_cache[key_l] = per_ref_qwen_call_macs(
                                                self.model,
                                                ctx.group_sizes,
                                                layer_fresh,
                                                uncond_n_text,
                                                active_kv_refs=kv_refs,
                                            )
                                        info_l = ctx.mac_cache[key_l]
                                        if layer_i == 0:
                                            omitted_uncond_macs += int(info_l["root_linear"])
                                        omitted_uncond_macs += int(info_l["per_block_total"])
                                ctx.theoretical_method += omitted_uncond_macs
                            neg_noise_pred = late_cfg_state.extrapolate_neg(
                                noise_pred,
                                step_idx=step_i,
                                branch_name="neg",
                                omitted_macs=omitted_uncond_macs,
                            )
                        else:
                            with self.model.cache_context("uncond"):
                                neg_noise_pred = self.model(
                                    hidden_states=latent_model_input,
                                    timestep=timestep / 1000,
                                    guidance=None,
                                    encoder_hidden_states_mask=negative_prompt_embeds_mask,
                                    encoder_hidden_states=negative_prompt_embeds,
                                    img_shapes=img_shapes,
                                    return_dict=False,
                                )[0]
                            neg_noise_pred = neg_noise_pred[:, : latents.size(1)]
                            if late_cfg_state is not None:
                                late_cfg_state.record_velocities(noise_pred, neg=neg_noise_pred)
                        comb_pred = neg_noise_pred + self.cfg * (noise_pred - neg_noise_pred)
                        cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                        noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                        noise_pred = comb_pred * (cond_norm / noise_norm)

                    latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    if online_observer is not None and step_i == online_observer.probe_step and online_decision is None:
                        online_decision = online_observer.finalize_and_decide()
                        if online_anchor_banks and 0 <= online_decision.selected_anchor_idx < len(online_anchor_banks):
                            ctx.cross_bank = online_anchor_banks[online_decision.selected_anchor_idx]
                        online_decision = _sanitize_qwen_decision_against_bank(
                            online_decision,
                            ctx.cross_bank,
                            ctx.group_sizes,
                            online_observer.cfg.mode,
                            current_hashes=hashes,
                            guard_policy=online_observer.cfg.structural_guard_policy,
                        )
                        online_observer.decision = online_decision
                        ctx.schedule = mutate_qwen_schedule_from_decision(ctx.schedule, online_decision, online_observer.cfg)
                        if supply_mode == "resident" and ctx.schedule.cross_calls_needed() and not ctx.resident_gpu_bank:
                            t_res1 = time.perf_counter()
                            rb, r_mode, req_b, fits = self._prepare_gpu_resident_bank(ctx.cross_bank, ctx.schedule, dev)
                            resident_preload_s += time.perf_counter() - t_res1
                            ctx.resident_gpu_bank = rb
                            ctx.resident_mode = r_mode
                            resident_mode = r_mode
                            full_resident_required_bytes = req_b
                            full_resident_fits_hbm = fits
                if capture_bank is not None and capture_stream is not None:
                    capture_bank.finalize_stream(capture_stream)
        finally:
            if vel_hook is not None:
                vel_hook.remove()
            if noisy_ffn_ctrl is not None:
                noisy_ffn_ctrl.clear()
            if late_cfg_state is not None:
                late_cfg_state.clear()

        denoise_cuda_s = 0.0
        if ev_den0 is not None:
            ev_den1 = torch.cuda.Event(enable_timing=True)
            ev_den1.record()
            torch.cuda.synchronize(dev)
            denoise_cuda_s = float(ev_den0.elapsed_time(ev_den1)) / 1000.0
        denoise_s = time.perf_counter() - t_den0
        resident_compute_s = max(0.0, denoise_s - ctx.resident_staging_excluded_s)

        # --- Stage 6: VAE Decode ---
        t_dec0 = time.perf_counter()
        unpacked = self.pipe._unpack_latents(latents, height, width, self.pipe.vae_scale_factor).to(self.pipe.vae.dtype)
        latents_mean = (
            torch.tensor(self.pipe.vae.config.latents_mean).view(1, self.pipe.vae.config.z_dim, 1, 1, 1).to(unpacked.device, unpacked.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.pipe.vae.config.latents_std).view(1, self.pipe.vae.config.z_dim, 1, 1, 1).to(
            unpacked.device, unpacked.dtype
        )
        unpacked = unpacked / latents_std + latents_mean
        decoded = self.pipe.vae.decode(unpacked, return_dict=False)[0][:, :, 0]
        out_image = self.pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        vae_decode_s = time.perf_counter() - t_dec0

        total_request_s = time.perf_counter() - req_t0
        h2d_bytes = (ctx.ring_buf.h2d_bytes if ctx.ring_buf is not None else 0) + ctx.h2d_bytes
        pool_stats = ctx.slot_pool.stats() if ctx.slot_pool is not None else None
        ring_bytes = ctx.ring_buf.ring_cpu_bytes if ctx.ring_buf is not None else 0
        ring_profile = ctx.ring_buf.profile_stats() if ctx.ring_buf is not None else None

        # Release temporary GPU ring/pool buffers immediately
        resident_gpu_bank.clear()
        ctx.within_bank.clear()
        ctx.ring_buf = None
        ctx.slot_pool = None
        gc.collect()
        if dev.type == "cuda":
            peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
            torch.cuda.empty_cache()
        else:
            peak_vram_mib = 0.0

        omitted_ffn_macs = int(noisy_ffn_ctrl.omitted_ffn_macs) if noisy_ffn_ctrl is not None else 0
        omitted_late_cfg_macs = int(late_cfg_state.omitted_macs) if late_cfg_state is not None else 0
        eff_theoretical_method = max(0, int(ctx.theoretical_method) - omitted_ffn_macs - omitted_late_cfg_macs)
        mac_speedup = float(ctx.theoretical_native) / float(eff_theoretical_method) if eff_theoretical_method else 1.0

        final_sched = ctx.schedule
        refresh_cfg = (
            {
                int(r)
                for r in (getattr(online_observer.cfg, "refresh_steps", ()) or ())
                if 0 <= int(r) < final_sched.steps
            }
            if online_observer is not None
            else set()
        )
        skipped_uncond_steps = set(late_cfg_state.executed_skipped_steps) if late_cfg_state is not None else set()
        n_fresh_steps = 0
        n_within_steps = 0
        n_cross_steps = 0
        n_refresh_steps = 0
        n_fresh_calls = 0
        n_within_calls = 0
        n_cross_calls = 0
        reuse_active = online_decision is None or online_decision.fallback_mode != "full_fresh"
        for s_idx in range(final_sched.steps):
            retired_s = final_sched.retired_refs_for_call(s_idx * final_sched.branches)
            step_acts = {
                final_sched.actions[s_idx][b_idx][k_idx]
                for b_idx in range(final_sched.branches)
                for k_idx in range(final_sched.n_refs)
                if k_idx not in retired_s
            }
            s_within = "within" in step_acts
            s_cross = "cross" in step_acts
            if s_within:
                n_within_steps += 1
            if s_cross:
                n_cross_steps += 1
            if not s_within and not s_cross:
                n_fresh_steps += 1
            if reuse_active and s_idx in refresh_cfg and not s_within and not s_cross:
                n_refresh_steps += 1
            for b_idx in range(final_sched.branches):
                if b_idx == 1 and s_idx in skipped_uncond_steps:
                    continue
                call_acts = {
                    final_sched.actions[s_idx][b_idx][k_idx]
                    for k_idx in range(final_sched.n_refs)
                    if k_idx not in retired_s
                }
                c_within = "within" in call_acts
                c_cross = "cross" in call_acts
                if c_within:
                    n_within_calls += 1
                if c_cross:
                    n_cross_calls += 1
                if not c_within and not c_cross:
                    n_fresh_calls += 1

        noisy_ffn_audit = noisy_ffn_ctrl.audit_dict() if noisy_ffn_ctrl is not None else None
        late_cfg_audit = late_cfg_state.audit_dict() if late_cfg_state is not None else None
        action_audit: dict[str, Any] = {
            "n_fresh_steps": int(n_fresh_steps),
            "n_within_steps": int(n_within_steps),
            "n_cross_steps": int(n_cross_steps),
            "n_refresh_steps": int(n_refresh_steps),
            "n_fresh_calls": int(n_fresh_calls),
            "n_within_calls": int(n_within_calls),
            "n_cross_calls": int(n_cross_calls),
            "actual_within_anchor_captures": [list(x) for x in sorted(ctx.actual_within_anchor_captures_set)],
            "actual_within_origins_read": sorted(ctx.actual_within_origins_read),
            "actual_cross_origins_read": sorted(ctx.actual_cross_origins_read),
            "noisy_ffn_audit": noisy_ffn_audit,
            "late_cfg_audit": late_cfg_audit,
            "n_noisy_skipped_sites": len(noisy_ffn_ctrl.executed_skip_sites) if noisy_ffn_ctrl is not None else 0,
            "n_noisy_skipped_blocks": 0,
            "n_late_cfg_skipped_steps": len(late_cfg_state.executed_skipped_steps) if late_cfg_state is not None else 0,
        }

        stats: dict[str, Any] = {
            "arm": schedule.name,
            "supply_mode": supply_mode,
            "resident_mode": resident_mode,
            "full_resident_required_gib": float(full_resident_required_bytes) / (1024.0**3),
            "full_resident_fits_hbm": bool(full_resident_fits_hbm),
            "resident_staging_excluded_s": float(ctx.resident_staging_excluded_s),
            "resident_compute_s": float(resident_compute_s),
            "group_sizes": list(ctx.group_sizes or []),
            "geometry": {
                "resolution_mode": "native" if preserve_native_ref_res else str(height),
                "target_hw": [int(height), int(width)],
                "vae_image_sizes": [list(sz) for sz in vae_image_sizes],
            },
            "n_text": ctx.n_text,
            "theoretical_native_macs": ctx.theoretical_native,
            "theoretical_method_macs": eff_theoretical_method,
            "theoretical_macs_speedup": mac_speedup,
            "action_audit": action_audit,
            "timings": {
                "preprocess_s": preprocess_s,
                "vit_s": sum(w for w, _ in vit_times),
                "vit_cuda_s": sum(c for _, c in vit_times),
                "vlm_llm_s": sum(w for w, _ in llm_times),
                "vlm_llm_pos_s": sum(w for w, _ in llm_times[:pos_llm_count]),
                "vlm_llm_neg_s": sum(w for w, _ in llm_times[pos_llm_count:]),
                "encode_prompt_s": encode_prompt_s,
                "vae_encode_s": vae_encode_s,
                "vae_encode_cuda_s": vae_encode_cuda_s,
                "frontend_s": frontend_s,
                "denoise_s": denoise_s,
                "denoise_cuda_s": denoise_cuda_s,
                "resident_preload_s": float(resident_preload_s),
                "resident_compute_s": float(resident_compute_s),
                "vae_decode_s": vae_decode_s,
                "total_request_s": total_request_s,
                "h2d_sync_wait_s": ctx.h2d_sync_wait_s,
            },
            "h2d_bytes": int(h2d_bytes),
            "ring_pinned_bytes": int(ring_bytes),
            "ring_profile": ring_profile,
            "slot_pool_stats": pool_stats,
            "sketch_bank": capture_sketch_bank,
            "online_decision": (
                {
                    "per_ref_scores": online_decision.per_ref_scores,
                    "sensitive_ref": online_decision.sensitive_ref,
                    "heterogeneity_ratio": online_decision.heterogeneity_ratio,
                    "reuse_refs": list(online_decision.reuse_refs),
                    "fresh_refs": list(online_decision.fresh_refs),
                    "fallback_mode": online_decision.fallback_mode,
                    "selected_anchor_idx": online_decision.selected_anchor_idx,
                    "gpu_sketch_ms": online_decision.gpu_sketch_ms,
                    "scalar_sync_ms": online_decision.scalar_sync_ms,
                    "plan_update_ms": online_decision.plan_update_ms,
                    "total_probe_ms": online_decision.total_probe_ms,
                    "structural_guard": online_decision.structural_guard,
                }
                if online_decision is not None
                else None
            ),
            "structural_guard": (online_decision.structural_guard if online_decision is not None else None),
            "capture_bytes": int(capture_bank.nbytes) if capture_bank is not None else 0,
            "capture_encode_s": float(capture_bank.encode_seconds) if capture_bank is not None else 0.0,
            "capture_d2h_s": float(capture_bank.d2h_seconds) if capture_bank is not None else 0.0,
            "peak_vram_mib": peak_vram_mib,
            "frontend_cache": frontend_cache.stats() if frontend_cache is not None else {},
            "cfg_velocity": velocity_tracker.summary() if velocity_tracker is not None else None,
            "drift_records": ctx.drift_records,
            "attn_mass_records": ctx.attn_mass_records,
            "prompt_embeds_cpu": prompt_embeds.detach().cpu(),
            "negative_prompt_embeds_cpu": negative_prompt_embeds.detach().cpu() if negative_prompt_embeds is not None else None,
            "image_latents_cpu": image_latents.detach().cpu(),
        }
        return out_image, capture_bank, stats
