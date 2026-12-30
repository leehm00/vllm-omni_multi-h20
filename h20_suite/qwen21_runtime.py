# SPDX-License-Identifier: Apache-2.0
"""Standalone zero-offload H20 runtime & native-KV benchmark for Qwen-Image-2.1 (arXiv:2612.18943)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import math
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .env_paths import ensure_diffusers_qwen21, find_qwen21_model, has_diffusers_qwen21, verify_zero_offload
from .fused_int8_rope import _alloc_cpu_maybe_pinned
from .metrics import compute_image_metrics, rgb_sha256
from .native_resolution import ResolutionMode, align_native_wh, resolve_native_canvas

_IMG_TOKENS_PER_SLOT = 4


class QwenImage21KVLayerCache:
    """Per-layer KV cache storing post-RoPE prefix K/V in ``(B, L_prefix, H, D)`` format."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def store(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k = k
        self.v = v

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None or self.v is None:
            raise RuntimeError("KV cache has not been populated yet.")
        return self.k, self.v


class QwenImage21KVCache:
    """Container for all transformer blocks' prefix KV caches."""

    def __init__(self, num_layers: int) -> None:
        self.layer_caches = [QwenImage21KVLayerCache() for _ in range(int(num_layers))]

    def get_layer(self, layer_idx: int) -> QwenImage21KVLayerCache:
        return self.layer_caches[layer_idx]


def apply_rotary_emb_qwen(
    x: torch.Tensor,
    freqs_cis: torch.Tensor | tuple[torch.Tensor, ...],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
) -> torch.Tensor:
    """Apply rotary embeddings to ``x`` of shape ``(B, S, H, D)``."""
    if use_real:
        cos, sin = freqs_cis  # type: ignore[misc]
        cos = cos[None, None].to(x.device)
        sin = sin[None, None].to(x.device)
        if use_real_unbind_dim == -1:
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` must be -1 or -2.")
        return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

    x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs = freqs_cis.unsqueeze(1)  # type: ignore[union-attr]
    x_out = torch.view_as_real(x_rotated * freqs).flatten(3)
    return x_out.type_as(x)


def dispatch_attention_fn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    backend: str | None = None,
    parallel_config: Any | None = None,
) -> torch.Tensor:
    """CPU/GPU SDPA fallback matching diffusers' ``(B, L, H, D)`` dispatch signature."""
    del backend, parallel_config
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
    return out.transpose(1, 2)


def _calculate_shift_fallback(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / float(max(1, max_seq_len - base_seq_len))
    b = base_shift - m * base_seq_len
    return float(image_seq_len * m + b)


def _retrieve_timesteps_fallback(
    scheduler: Any,
    num_inference_steps: int,
    device: str | torch.device | None = None,
    *,
    sigmas: Any | None = None,
    mu: float | None = None,
) -> tuple[torch.Tensor, int]:
    set_ts = scheduler.set_timesteps
    params = set(inspect.signature(set_ts).parameters.keys())
    kw: dict[str, Any] = {}
    if "device" in params and device is not None:
        kw["device"] = device
    if "mu" in params and mu is not None:
        kw["mu"] = mu
    if sigmas is not None and "sigmas" in params:
        set_ts(sigmas=sigmas, **kw)
    else:
        set_ts(num_inference_steps, **kw)
    timesteps = scheduler.timesteps
    return timesteps, len(timesteps)


def _resolve_pipeline_helpers() -> tuple[Callable[..., float], Callable[..., tuple[torch.Tensor, int]]]:
    try:
        mod = importlib.import_module("diffusers.pipelines.qwenimage21.pipeline_qwenimage21")
        calc = getattr(mod, "calculate_shift", None)
        retr = getattr(mod, "retrieve_timesteps", None)
        if callable(calc) and callable(retr):
            return calc, retr
    except Exception:
        pass
    return _calculate_shift_fallback, _retrieve_timesteps_fallback


def _resolve_kv_cache_cls(transformer: Any) -> type[Any]:
    try:
        tr_mod = importlib.import_module(transformer.__class__.__module__)
        cls = getattr(tr_mod, "QwenImage21KVCache", None)
        if cls is not None:
            return cls
    except Exception:
        pass
    try:
        mod = importlib.import_module("diffusers.models.transformers.transformer_qwenimage21")
        cls = getattr(mod, "QwenImage21KVCache", None)
        if cls is not None:
            return cls
    except Exception:
        pass
    return QwenImage21KVCache


def _read_kv_cache_layer(kv_cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if kv_cache is None:
        return None
    layer_caches = getattr(kv_cache, "layer_caches", None)
    if isinstance(layer_caches, list | tuple) and 0 <= layer_idx < len(layer_caches):
        try:
            k, v = layer_caches[layer_idx].get()
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                return k, v
        except Exception:
            return None
    get_layer = getattr(kv_cache, "get_layer", None)
    if callable(get_layer):
        try:
            k, v = get_layer(layer_idx).get()
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                return k, v
        except Exception:
            return None
    return None


def _package_version(name: str) -> str | None:
    """Safely query an installed package version without eager heavy imports."""
    try:
        return str(metadata.version(name))
    except Exception:
        return None


def check_qwen21_runtime_support(model_dir: Path | str | None = None) -> dict[str, Any]:
    """Check offline weights and lazy diffusers/transformers/torch support for Qwen-Image-2.1."""
    explicit_dir = Path(model_dir).expanduser() if model_dir is not None else None
    if explicit_dir is not None:
        resolved_dir = explicit_dir.resolve() if explicit_dir.exists() else explicit_dir
        model_dir_exists = explicit_dir.is_dir()
        has_model_index = model_dir_exists and (explicit_dir / "model_index.json").is_file()
        has_transformer_cfg = model_dir_exists and (explicit_dir / "transformer" / "config.json").is_file()
    else:
        found = find_qwen21_model(None)
        resolved_dir = found
        model_dir_exists = found is not None
        has_model_index = bool(found is not None and (found / "model_index.json").is_file())
        has_transformer_cfg = bool(found is not None and (found / "transformer" / "config.json").is_file())

    diffusers_has_qwen21, diffusers_msg = has_diffusers_qwen21()
    diffusers_ver = _package_version("diffusers")
    transformers_ver = _package_version("transformers")
    torch_ver = _package_version("torch") or str(getattr(torch, "__version__", "unknown"))

    reasons: list[str] = []
    if not model_dir_exists:
        reasons.append("model_dir not found")
    else:
        if not has_model_index:
            reasons.append("missing model_index.json")
        if not has_transformer_cfg:
            reasons.append("missing transformer/config.json")
    if not diffusers_has_qwen21:
        reasons.append(diffusers_msg)

    ready = bool(model_dir_exists and has_model_index and has_transformer_cfg and diffusers_has_qwen21)
    return {
        "model_dir": str(resolved_dir) if resolved_dir is not None else None,
        "model_dir_exists": bool(model_dir_exists),
        "has_model_index": bool(has_model_index),
        "has_transformer_config": bool(has_transformer_cfg),
        "diffusers_has_qwen21": bool(diffusers_has_qwen21),
        "diffusers_version": diffusers_ver,
        "transformers_version": transformers_ver,
        "torch_version": torch_ver,
        "ready": ready,
        "reason": "ready" if ready else "; ".join(reasons),
    }


@dataclass
class Qwen21PrefixKVBank:
    """Prefix KV cache container storing ``(B, L_prefix, H, D)`` post-RoPE prefix K/V and joint HS."""

    ref_hashes: tuple[str, ...] = ()
    ref_token_counts: tuple[int, ...] = ()
    layer_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    prefix_joint_hs: torch.Tensor | None = None
    ref_end_positions: tuple[int, ...] = ()
    vae_ref_latents: dict[str, torch.Tensor] = field(default_factory=dict)
    prefix_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ref_hashes = tuple(str(h) for h in self.ref_hashes)
        self.ref_token_counts = tuple(int(c) for c in self.ref_token_counts)
        self.ref_end_positions = tuple(int(p) for p in self.ref_end_positions)
        if self.ref_hashes and self.ref_token_counts and len(self.ref_hashes) != len(self.ref_token_counts):
            raise ValueError(
                f"ref_hashes len ({len(self.ref_hashes)}) != ref_token_counts len ({len(self.ref_token_counts)})"
            )

    def common_prefix_len(self, new_ref_hashes: Sequence[str]) -> tuple[int, int, float]:
        """Return ``(n_shared_refs, n_shared_ref_tokens, reusable_prefix_ratio)`` for contiguous leading match."""
        if not self.ref_hashes or not new_ref_hashes:
            return 0, 0, 0.0

        n_shared_refs = 0
        for old_h, new_h in zip(self.ref_hashes, new_ref_hashes):
            if str(old_h) != str(new_h):
                break
            n_shared_refs += 1

        if n_shared_refs == 0:
            return 0, 0, 0.0

        n_shared_tokens = int(sum(self.ref_token_counts[:n_shared_refs])) if self.ref_token_counts else 0
        reusable_prefix_ratio = float(n_shared_refs) / float(len(new_ref_hashes))
        return int(n_shared_refs), n_shared_tokens, reusable_prefix_ratio

    def store_layer_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cpu_offload: bool = False,
        pin_memory: bool = True,
        copy_on_device: bool = True,
    ) -> None:
        """Store detached ``(B, L_prefix, H, D)`` prefix ``(K, V)`` tensors on device or pinned CPU RAM."""
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"Expected 4D (B, L_prefix, H, D) tensors, got k={k.shape}, v={v.shape}")
        k_det = k.detach().contiguous()
        v_det = v.detach().contiguous()
        if cpu_offload and k_det.device.type != "cpu":
            k_host, _ = _alloc_cpu_maybe_pinned(tuple(k_det.shape), dtype=k_det.dtype, pin_memory=pin_memory)
            v_host, _ = _alloc_cpu_maybe_pinned(tuple(v_det.shape), dtype=v_det.dtype, pin_memory=pin_memory)
            k_host.copy_(k_det, non_blocking=False)
            v_host.copy_(v_det, non_blocking=False)
            self.layer_kv[int(layer_idx)] = (k_host, v_host)
        elif copy_on_device:
            self.layer_kv[int(layer_idx)] = (k_det.clone(), v_det.clone())
        else:
            self.layer_kv[int(layer_idx)] = (k_det, v_det)

    def store_prefix_joint_hs(
        self,
        hs: torch.Tensor,
        *,
        cpu_offload: bool = False,
        pin_memory: bool = True,
    ) -> None:
        """Store detached ``[1, L_prefix, D]`` pre-block-0 ``joint_hidden_states``."""
        hs_det = hs[:1].detach().contiguous()
        if cpu_offload and hs_det.device.type != "cpu":
            hs_host, _ = _alloc_cpu_maybe_pinned(tuple(hs_det.shape), dtype=hs_det.dtype, pin_memory=pin_memory)
            hs_host.copy_(hs_det, non_blocking=False)
            self.prefix_joint_hs = hs_host
        else:
            self.prefix_joint_hs = hs_det.clone()

    def total_bytes(self) -> int:
        """Return total tensor bytes across cached layer K/V pairs, prefix_joint_hs, and VAE latents."""
        total = 0
        for k, v in self.layer_kv.values():
            total += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        if self.prefix_joint_hs is not None:
            total += int(self.prefix_joint_hs.numel() * self.prefix_joint_hs.element_size())
        for lat in self.vae_ref_latents.values():
            total += int(lat.numel() * lat.element_size())
        return total

    def clear(self) -> None:
        """Release all cached prefix K/V tensors, prefix hidden states, VAE latents, and metadata."""
        self.ref_hashes = ()
        self.ref_token_counts = ()
        self.layer_kv.clear()
        self.prefix_joint_hs = None
        self.ref_end_positions = ()
        self.vae_ref_latents.clear()
        self.prefix_metadata.clear()


def load_qwen21_pipeline(model_path: str | Path, *, device: str = "cuda:0") -> tuple[Any, dict[str, Any]]:
    """Load standalone ``QwenImage21Pipeline`` in BF16 with zero CPU offload."""
    ok, msg = ensure_diffusers_qwen21()
    if not ok:
        raise RuntimeError(
            f"Cannot load QwenImage21Pipeline: {msg}. "
            "Install a diffusers build that exposes QwenImage21Pipeline or use make_tiny_qwen21_mock_pipeline()."
        )

    model_dir = Path(model_path).expanduser().resolve()
    if not model_dir.is_dir() or not (model_dir / "model_index.json").is_file():
        raise FileNotFoundError(f"Qwen-Image-2.1 model directory invalid or missing model_index.json: {model_dir}")

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device!r} but torch.cuda.is_available() is False")

    diffusers_mod = importlib.import_module("diffusers")
    pipe_cls = getattr(diffusers_mod, "QwenImage21Pipeline")

    pipe = pipe_cls.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = pipe.to(dev)
    offload_info = verify_zero_offload(pipe, components=("vae", "text_encoder", "transformer"))
    return pipe, {
        "model_path": str(model_dir),
        "device": str(dev),
        "dtype": "bfloat16",
        "zero_offload": offload_info,
        "qwen21_loader_detail": msg,
    }


def _inspect_qwen21_transformer_layout(transformer: Any) -> tuple[bool, str, dict[str, Any]]:
    """Verify that ``transformer`` matches the official QwenImage21Transformer2DModel block/attn/cache contract."""
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None or not isinstance(blocks, Sequence | nn.ModuleList) or len(blocks) == 0:
        return False, "transformer lacks non-empty transformer_blocks", {}

    cfg = getattr(transformer, "config", None)
    if not bool(getattr(cfg, "causal_condition", False)):
        return False, "transformer.config.causal_condition is not True", {}

    if not callable(getattr(transformer, "build_token_metadata", None)):
        return False, "transformer lacks build_token_metadata()", {}
    if getattr(transformer, "norm_out", None) is None or getattr(transformer, "proj_out", None) is None:
        return False, "transformer lacks norm_out/proj_out", {}

    tr_params = set(inspect.signature(transformer.forward).parameters.keys())
    for req_p in ("kv_cache", "kv_cache_mode", "img_shapes", "img_mask"):
        if req_p not in tr_params:
            return False, f"transformer.forward missing required parameter {req_p!r}", {}

    try:
        tr_mod = importlib.import_module(transformer.__class__.__module__)
    except Exception as exc:
        return False, f"failed to import transformer module: {exc}", {}

    rope_fn = getattr(tr_mod, "apply_rotary_emb_qwen", None)
    disp_fn = getattr(tr_mod, "dispatch_attention_fn", None)
    if not callable(rope_fn) or not callable(disp_fn):
        return False, "transformer module lacks apply_rotary_emb_qwen or dispatch_attention_fn", {}

    supported_proc_names = {
        "QwenImage21AttnProcessor",
        "QwenImage21FlexAttnProcessor",
        "_MockQwen21AttnProcessor",
    }
    req_blk_params = {
        "hidden_states",
        "rotary_emb",
        "attention_mask",
        "target_token_mask",
        "layer_cache",
        "kv_cache_mode",
        "segments",
        "key_valid",
    }
    for idx, blk in enumerate(blocks):
        blk_params = set(inspect.signature(blk.forward).parameters.keys())
        missing_blk = req_blk_params - blk_params
        if missing_blk:
            return False, f"transformer_blocks[{idx}].forward missing {sorted(missing_blk)}", {}
        attn = getattr(blk, "attn", None)
        if attn is None:
            return False, f"transformer_blocks[{idx}] lacks .attn", {}
        for attr in ("to_q", "to_k", "to_v", "norm_q", "norm_k", "to_out", "heads", "processor"):
            if not hasattr(attn, attr):
                return False, f"transformer_blocks[{idx}].attn lacks .{attr}", {}
        proc = getattr(attn, "processor", None)
        proc_name = type(proc).__name__
        if not callable(proc) or proc_name not in supported_proc_names:
            return (
                False,
                f"transformer_blocks[{idx}].attn.processor {proc_name!r} is unsupported",
                {"processor": proc_name},
            )

    return (
        True,
        "verified official QwenImage21 block/attn/cache layout",
        {
            "num_layers": len(blocks),
            "tr_mod": tr_mod,
            "apply_rotary_emb_qwen": rope_fn,
            "dispatch_attention_fn": disp_fn,
            "block_mask_cls": getattr(tr_mod, "BlockMask", None),
            "create_block_mask_fn": getattr(tr_mod, "create_block_mask", None),
            "flex_block_size": int(getattr(tr_mod, "_FLEX_BLOCK_SIZE", 128)),
        },
    )


@dataclass
class _CrossPrefixHookSession:
    """Mutable state collected during a single denoising run."""

    n_shared_refs: int
    n_shared_tokens: int
    reusable_prefix_ratio: float
    reusable_prefix_ratio_effective: float
    new_ref_hashes: tuple[str, ...]
    new_ref_token_counts: tuple[int, ...]
    ref_end_positions: tuple[int, ...]
    prefix_len: int
    shared_prefix_end: int = 0
    vlm_prefix_exact_match: bool = True
    prefix_hs_max_diff: float = 0.0
    prefix_fallback_reason: str | None = None
    hook_mode: str = "disabled"
    reason: str | None = None
    mechanism_valid: bool = False
    captured_layer_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    captured_prefix_joint_hs: torch.Tensor | None = None
    q_tokens_computed_total: int = 0
    steps_executed: int = 0
    reused_cross_prefix_tokens: int = 0
    reused_intra_kv_tokens: int = 0


def _build_shifted_flex_block_mask(
    *,
    create_block_mask_fn: Any,
    flex_block_size: int,
    image_ids: torch.Tensor,
    key_valid: torch.Tensor | None,
    batch_size: int,
    q_seq_len: int,
    kv_seq_len: int,
    shared_prefix_end: int,
    device: torch.device,
) -> Any:
    """Build shifted FlexAttention BlockMask for suffix queries ``[shared_prefix_end, kv_seq_len)``."""
    padded_q_len = int(math.ceil(q_seq_len / flex_block_size) * flex_block_size)
    padded_kv_len = int(math.ceil(kv_seq_len / flex_block_size) * flex_block_size)
    pad_image_ids = F.pad(image_ids.to(device=device), (0, padded_kv_len - kv_seq_len), value=-1)
    if key_valid is None:
        pad_key_valid = torch.ones(batch_size, padded_kv_len, dtype=torch.bool, device=device)
    else:
        pad_key_valid = F.pad(key_valid.bool().to(device=device), (0, padded_kv_len - kv_seq_len), value=False)

    def mask_mod(batch_idx: Any, head_idx: Any, q_idx: Any, kv_idx: Any) -> Any:
        del head_idx
        is_padding = (q_idx >= q_seq_len) | (kv_idx >= kv_seq_len)
        q_global = q_idx + shared_prefix_end
        q_clamped = torch.clamp(q_global, max=padded_kv_len - 1)
        kv_clamped = torch.clamp(kv_idx, max=padded_kv_len - 1)
        q_image_id = pad_image_ids[q_clamped]
        kv_image_id = pad_image_ids[kv_clamped]
        same_image_block = (q_image_id == kv_image_id) & (q_image_id >= 0)
        allowed = ((q_global >= kv_idx) | same_image_block) & pad_key_valid[batch_idx, kv_clamped]
        return allowed & ~is_padding

    return create_block_mask_fn(
        mask_mod,
        B=batch_size,
        H=None,
        Q_LEN=padded_q_len,
        KV_LEN=padded_kv_len,
        device=device,
        _compile=False,
    )


def _install_qwen21_cross_prefix_hook(
    transformer: Any,
    *,
    prefix_bank: Qwen21PrefixKVBank | None,
    new_ref_hashes: Sequence[str],
    new_ref_token_counts: Sequence[int],
    ref_end_positions: Sequence[int],
    prefix_len: int,
    image_ids: torch.Tensor,
    cond_cache: Any,
    cpu_offload_bank: bool = False,
) -> tuple[_CrossPrefixHookSession, Callable[..., Qwen21PrefixKVBank | None]]:
    """Install reversible Step-0 prefix KV reuse/capture hooks matching official QwenImage21 semantics."""
    hashes_tuple = tuple(str(h) for h in new_ref_hashes)
    counts_tuple = tuple(int(c) for c in new_ref_token_counts)
    ends_tuple = tuple(int(p) for p in ref_end_positions)

    if prefix_bank is not None:
        n_shared_refs, n_shared_tokens, ratio = prefix_bank.common_prefix_len(hashes_tuple)
    else:
        n_shared_refs, n_shared_tokens, ratio = 0, 0, 0.0

    cand_shared_end = (
        int(prefix_bank.ref_end_positions[n_shared_refs - 1])
        if (prefix_bank is not None and n_shared_refs > 0 and n_shared_refs <= len(prefix_bank.ref_end_positions))
        else 0
    )

    session = _CrossPrefixHookSession(
        n_shared_refs=n_shared_refs,
        n_shared_tokens=n_shared_tokens,
        reusable_prefix_ratio=ratio,
        reusable_prefix_ratio_effective=ratio if cand_shared_end > 0 else 0.0,
        new_ref_hashes=hashes_tuple,
        new_ref_token_counts=counts_tuple,
        ref_end_positions=ends_tuple,
        prefix_len=int(prefix_len),
        shared_prefix_end=cand_shared_end,
    )

    supported, reason, layout_info = _inspect_qwen21_transformer_layout(transformer)
    if not supported:
        session.hook_mode = "unsupported_layout"
        session.reason = reason
        session.mechanism_valid = False
        session.shared_prefix_end = 0
        session.reusable_prefix_ratio_effective = 0.0

        def _restore_unsupported(build_bank: bool = True) -> Qwen21PrefixKVBank | None:
            if not build_bank:
                return None
            return Qwen21PrefixKVBank(
                ref_hashes=hashes_tuple,
                ref_token_counts=counts_tuple,
                ref_end_positions=ends_tuple,
                prefix_metadata={"hook_mode": "unsupported_layout", "reason": reason},
            )

        return session, _restore_unsupported

    is_mock = bool(getattr(transformer, "is_mock_qwen21_transformer", False))
    num_layers = int(layout_info["num_layers"])
    rope_fn = layout_info["apply_rotary_emb_qwen"]
    disp_fn = layout_info["dispatch_attention_fn"]
    block_mask_cls = layout_info["block_mask_cls"]
    create_block_mask_fn = layout_info["create_block_mask_fn"]
    flex_block_size = int(layout_info["flex_block_size"])

    state: dict[str, Any] = {
        "reuse_active": False,
        "step0_cond_done": False,
        "shifted_block_mask": None,
        "inject_kv": {},
        "active_shared_end": 0,
    }

    blocks = transformer.transformer_blocks
    orig_processors = [blk.attn.processor for blk in blocks]
    handles: list[Any] = []

    def _slice_arg_or_kw(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        pos: int,
        key: str,
        start_idx: int,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if key in kwargs and isinstance(kwargs[key], torch.Tensor):
            new_kw = dict(kwargs)
            new_kw[key] = new_kw[key][start_idx:]
            return args, new_kw
        if pos < len(args) and isinstance(args[pos], torch.Tensor):
            new_args = list(args)
            new_args[pos] = new_args[pos][start_idx:]
            return tuple(new_args), kwargs
        return args, kwargs

    def _block0_pre_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        del module
        hs = kwargs.get("hidden_states", args[0] if args else None)
        kv_mode = kwargs.get("kv_cache_mode", args[6] if len(args) > 6 else None)
        layer_cache = kwargs.get("layer_cache", args[5] if len(args) > 5 else None)

        # Only run Step-0 prefix capture/reuse on the conditional pass (never uncond CFG pass).
        is_cond_step0 = (not state["step0_cond_done"]) and (
            cond_cache is None or layer_cache is None or layer_cache is cond_cache.layer_caches[0]
        )
        if not is_cond_step0 or not isinstance(hs, torch.Tensor) or hs.ndim != 3:
            if isinstance(hs, torch.Tensor):
                session.q_tokens_computed_total += int(hs.shape[1])
                session.steps_executed += 1
                if kv_mode == "cached":
                    session.reused_intra_kv_tokens += int(prefix_len)
            return None

        state["step0_cond_done"] = True
        if session.prefix_len > 0 and hs.shape[1] >= session.prefix_len:
            hs_slice = hs[:1, : session.prefix_len, :].detach().contiguous()
            if cpu_offload_bank and hs_slice.device.type != "cpu":
                hs_host, _ = _alloc_cpu_maybe_pinned(tuple(hs_slice.shape), dtype=hs_slice.dtype, pin_memory=True)
                hs_host.copy_(hs_slice, non_blocking=False)
                session.captured_prefix_joint_hs = hs_host
            else:
                session.captured_prefix_joint_hs = hs_slice.clone()

        eff_end = cand_shared_end
        fallback_reason: str | None = None
        exact_match = True
        hs_max_diff = 0.0

        if prefix_bank is not None and n_shared_refs > 0:
            if eff_end <= 0:
                exact_match = False
                fallback_reason = "missing_ref_end_positions"
                eff_end = 0
            elif len(ends_tuple) < n_shared_refs or ends_tuple[n_shared_refs - 1] != eff_end:
                exact_match = False
                fallback_reason = "ref_end_position_mismatch"
                eff_end = 0
            elif cond_cache is None or kv_mode != "extract":
                exact_match = False
                fallback_reason = "kv_cache_extract_unavailable"
                eff_end = 0
            elif len(prefix_bank.layer_kv) != num_layers:
                exact_match = False
                fallback_reason = "incomplete_cached_layer_kv"
                eff_end = 0
            elif not all(
                k.ndim == 4 and v.ndim == 4 and k.shape[1] >= eff_end and v.shape[1] >= eff_end
                for k, v in prefix_bank.layer_kv.values()
            ):
                exact_match = False
                fallback_reason = "invalid_cached_kv_shape"
                eff_end = 0
            elif prefix_bank.prefix_joint_hs is None or prefix_bank.prefix_joint_hs.shape[1] < eff_end:
                exact_match = False
                fallback_reason = "vlm_prefix_mismatch"
                eff_end = 0
            elif hs.shape[1] <= eff_end:
                exact_match = False
                fallback_reason = "suffix_empty"
                eff_end = 0
            else:
                cached_hs = prefix_bank.prefix_joint_hs[:, :eff_end, :].to(
                    device=hs.device, dtype=torch.float32
                )
                cur_hs = hs[:1, :eff_end, :].to(dtype=torch.float32)
                if cached_hs.shape != cur_hs.shape:
                    exact_match = False
                    fallback_reason = "vlm_prefix_mismatch"
                    eff_end = 0
                else:
                    hs_max_diff = float((cur_hs - cached_hs).abs().max().item())
                    tol = 1e-2 if hs.dtype in (torch.bfloat16, torch.float16) else 1e-4
                    if hs_max_diff > tol:
                        exact_match = False
                        fallback_reason = "vlm_prefix_mismatch"
                        eff_end = 0

        session.vlm_prefix_exact_match = bool(exact_match)
        session.prefix_hs_max_diff = float(hs_max_diff)
        session.prefix_fallback_reason = fallback_reason
        session.shared_prefix_end = int(eff_end)
        session.reusable_prefix_ratio_effective = float(ratio) if eff_end > 0 else 0.0

        if eff_end > 0 and prefix_bank is not None:
            # Stream prefix KV one layer at a time inside _proc instead of staging all 32 layers on GPU.
            state["inject_kv"] = {}
            state["inject_meta"] = (hs.device, hs.dtype, int(eff_end))
            state["active_shared_end"] = eff_end
            state["reuse_active"] = True
            session.reused_cross_prefix_tokens += eff_end
            session.hook_mode = "mock_exact_prefix_reuse" if is_mock else "diffusers_kv_cache_prefix_reuse"
            session.mechanism_valid = True

            # Slice hidden_states, rotary_emb, and target_token_mask for block 0.
            new_args = list(args)
            new_kw = dict(kwargs)
            if "hidden_states" in new_kw:
                new_kw["hidden_states"] = new_kw["hidden_states"][:, eff_end:, :]
            elif new_args:
                new_args[0] = new_args[0][:, eff_end:, :]
            args_tup, new_kw = _slice_arg_or_kw(tuple(new_args), new_kw, 2, "rotary_emb", eff_end)
            args_tup, new_kw = _slice_arg_or_kw(args_tup, new_kw, 4, "target_token_mask", eff_end)

            session.q_tokens_computed_total += int(hs.shape[1] - eff_end)
            session.steps_executed += 1
            return args_tup, new_kw

        state["active_shared_end"] = 0
        state["reuse_active"] = False
        session.q_tokens_computed_total += int(hs.shape[1])
        session.steps_executed += 1
        if fallback_reason == "vlm_prefix_mismatch":
            session.hook_mode = "vlm_prefix_mismatch_fallback"
        else:
            session.hook_mode = "mock_prefix_capture" if is_mock else "diffusers_kv_cache_capture"
        session.mechanism_valid = True
        return None

    def _later_block_pre_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        del module
        eff_end = int(state["active_shared_end"])
        if not state["reuse_active"] or eff_end <= 0:
            return None
        args_tup, new_kw = _slice_arg_or_kw(args, kwargs, 2, "rotary_emb", eff_end)
        args_tup, new_kw = _slice_arg_or_kw(args_tup, new_kw, 4, "target_token_mask", eff_end)
        return args_tup, new_kw

    def _norm_out_pre_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        del module
        eff_end = int(state["active_shared_end"])
        if not state["reuse_active"] or eff_end <= 0:
            return None
        return _slice_arg_or_kw(args, kwargs, 2, "target_token_mask", eff_end)

    def _make_step0_processor(layer_idx: int, orig_proc: Any) -> Callable[..., torch.Tensor]:
        def _proc(
            attn: Any,
            hidden_states: torch.Tensor,
            attention_mask: Any | None = None,
            rotary_emb: torch.Tensor | None = None,
            layer_cache: Any | None = None,
            kv_cache_mode: str | None = None,
            cache_write_slice: slice | None = None,
            segments: list[tuple[int, int, bool]] | None = None,
            key_valid: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if not state["reuse_active"]:
                return orig_proc(
                    attn,
                    hidden_states,
                    attention_mask=attention_mask,
                    rotary_emb=rotary_emb,
                    layer_cache=layer_cache,
                    kv_cache_mode=kv_cache_mode,
                    cache_write_slice=cache_write_slice,
                    segments=segments,
                    key_valid=key_valid,
                )

            eff_end = int(state["active_shared_end"])
            query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
            key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
            value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

            query = attn.norm_q(query).to(value.dtype)
            key = attn.norm_k(key).to(value.dtype)

            if rotary_emb is not None:
                query = rope_fn(query, rotary_emb, use_real=False)
                key = rope_fn(key, rotary_emb, use_real=False)

            inject_meta = state.get("inject_meta")
            if layer_idx in state["inject_kv"]:
                k_pre, v_pre = state["inject_kv"].pop(layer_idx)
            elif inject_meta is not None and prefix_bank is not None and layer_idx in prefix_bank.layer_kv:
                inj_dev, inj_dt, inj_end = inject_meta
                k_full, v_full = prefix_bank.layer_kv[layer_idx]
                k_pre = k_full[:, :inj_end, :, :].to(device=inj_dev, dtype=inj_dt)
                v_pre = v_full[:, :inj_end, :, :].to(device=inj_dev, dtype=inj_dt)
            else:
                raise RuntimeError(f"Missing prefix KV injection tensor for layer {layer_idx}")
            key = torch.cat([k_pre, key], dim=1)
            value = torch.cat([v_pre, value], dim=1)
            del k_pre, v_pre

            if layer_cache is not None and kv_cache_mode == "extract":
                layer_cache.store(
                    key[:, : session.prefix_len].clone(),
                    value[:, : session.prefix_len].clone(),
                )

            seq_len_q = int(query.shape[1])
            seq_len_kv = int(key.shape[1])
            par_cfg = getattr(orig_proc, "_parallel_config", None)

            if segments is not None:
                seg_prefix_len = segments[-1][1] if segments else 0
                outputs: list[torch.Tensor] = []
                for start, end, is_text in segments:
                    if end <= eff_end:
                        continue
                    eff_start = max(start, eff_end)
                    q_s = eff_start - eff_end
                    q_e = end - eff_end
                    seg_mask = None
                    if is_text:
                        seg_len = end - start
                        seg_mask = torch.cat(
                            [
                                torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                                torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                            ],
                            dim=1,
                        )[None, None]
                        if eff_start > start:
                            seg_mask = seg_mask[:, :, eff_start - start :, :]
                    if key_valid is not None:
                        seg_kv_valid = key_valid[:, None, None, :end]
                        seg_mask = seg_kv_valid if seg_mask is None else (seg_mask & seg_kv_valid)
                    outputs.append(
                        disp_fn(
                            query[:, q_s:q_e],
                            key[:, :end],
                            value[:, :end],
                            attn_mask=seg_mask,
                            dropout_p=0.0,
                            backend=None,
                            parallel_config=par_cfg,
                        )
                    )
                tgt_q_s = max(seg_prefix_len, eff_end) - eff_end
                outputs.append(
                    disp_fn(
                        query[:, tgt_q_s:],
                        key,
                        value,
                        attn_mask=None if key_valid is None else key_valid[:, None, None, :],
                        dropout_p=0.0,
                        backend=None,
                        parallel_config=par_cfg,
                    )
                )
                attn_out = torch.cat(outputs, dim=1)
            elif block_mask_cls is not None and isinstance(attention_mask, block_mask_cls):
                if state["shifted_block_mask"] is None:
                    state["shifted_block_mask"] = _build_shifted_flex_block_mask(
                        create_block_mask_fn=create_block_mask_fn,
                        flex_block_size=flex_block_size,
                        image_ids=image_ids,
                        key_valid=key_valid,
                        batch_size=int(query.shape[0]),
                        q_seq_len=seq_len_q,
                        kv_seq_len=seq_len_kv,
                        shared_prefix_end=eff_end,
                        device=query.device,
                    )
                pad_q = int(math.ceil(seq_len_q / flex_block_size) * flex_block_size) - seq_len_q
                pad_kv = int(math.ceil(seq_len_kv / flex_block_size) * flex_block_size) - seq_len_kv
                q_pad = F.pad(query, (0, 0, 0, 0, 0, pad_q)) if pad_q else query
                k_pad = F.pad(key, (0, 0, 0, 0, 0, pad_kv)) if pad_kv else key
                v_pad = F.pad(value, (0, 0, 0, 0, 0, pad_kv)) if pad_kv else value
                attn_out = disp_fn(
                    q_pad,
                    k_pad,
                    v_pad,
                    attn_mask=state["shifted_block_mask"],
                    dropout_p=0.0,
                    backend="flex",
                    parallel_config=par_cfg,
                )
            else:
                attn_out = disp_fn(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    backend=getattr(orig_proc, "_attention_backend", None),
                    parallel_config=par_cfg,
                )

            attn_out = attn_out[:, :seq_len_q].flatten(2, 3).type_as(query)
            attn_out = attn.to_out[0](attn_out)
            return attn.to_out[1](attn_out)

        return _proc

    def _tr_post_hook(module: Any, args: Any, kwargs: Any, output: Any) -> None:
        del module, args, kwargs, output
        state["reuse_active"] = False
        state["active_shared_end"] = 0
        state["inject_kv"].clear()
        state["inject_meta"] = None
        state["shifted_block_mask"] = None

    try:
        handles.append(blocks[0].register_forward_pre_hook(_block0_pre_hook, with_kwargs=True))
        for blk in blocks[1:]:
            handles.append(blk.register_forward_pre_hook(_later_block_pre_hook, with_kwargs=True))
        handles.append(transformer.norm_out.register_forward_pre_hook(_norm_out_pre_hook, with_kwargs=True))
        handles.append(transformer.register_forward_hook(_tr_post_hook, with_kwargs=True))

        for l_idx, blk in enumerate(blocks):
            blk.attn.processor = _make_step0_processor(l_idx, orig_processors[l_idx])
    except BaseException:
        for h in handles:
            h.remove()
        for l_idx, blk in enumerate(blocks):
            blk.attn.processor = orig_processors[l_idx]
        state.clear()
        raise

    def _restore_and_build_bank(build_bank: bool = True) -> Qwen21PrefixKVBank | None:
        for h in handles:
            h.remove()
        for l_idx, blk in enumerate(blocks):
            blk.attn.processor = orig_processors[l_idx]
        state.clear()
        if not build_bank:
            session.captured_prefix_joint_hs = None
            session.captured_layer_kv.clear()
            return None

        out_bank = Qwen21PrefixKVBank(
            ref_hashes=hashes_tuple,
            ref_token_counts=counts_tuple,
            ref_end_positions=ends_tuple,
            prefix_metadata={
                "hook_mode": session.hook_mode,
                "reason": session.reason,
                "source_shared_refs": session.n_shared_refs,
                "source_shared_tokens": session.n_shared_tokens,
                "shared_prefix_end": session.shared_prefix_end,
                "vlm_prefix_exact_match": session.vlm_prefix_exact_match,
                "prefix_hs_max_diff": session.prefix_hs_max_diff,
                "prefix_fallback_reason": session.prefix_fallback_reason,
            },
        )
        if session.captured_prefix_joint_hs is not None:
            out_bank.store_prefix_joint_hs(session.captured_prefix_joint_hs, cpu_offload=cpu_offload_bank)
            session.captured_prefix_joint_hs = None

        # Stream prefix (B, L_prefix, H, D) K/V directly from cond_cache without redundant GPU clones.
        if cond_cache is not None and session.prefix_len > 0:
            for l_idx in range(num_layers):
                pair = _read_kv_cache_layer(cond_cache, l_idx)
                if (
                    pair is None
                    or pair[0].ndim != 4
                    or pair[1].ndim != 4
                    or pair[0].shape != pair[1].shape
                    or pair[0].shape[1] < session.prefix_len
                ):
                    out_bank.layer_kv.clear()
                    break
                out_bank.store_layer_kv(
                    l_idx,
                    pair[0][:, : session.prefix_len, :, :],
                    pair[1][:, : session.prefix_len, :, :],
                    cpu_offload=cpu_offload_bank,
                    copy_on_device=False,
                )
                # Transfer ownership out of cond_cache layer by layer to avoid 2x GPU KV spike.
                layer_caches = getattr(cond_cache, "layer_caches", None)
                if isinstance(layer_caches, list | tuple) and 0 <= l_idx < len(layer_caches):
                    layer_caches[l_idx].k = None
                    layer_caches[l_idx].v = None
        session.captured_layer_kv.clear()
        return out_bank

    return session, _restore_and_build_bank


class Qwen21Runtime:
    """Zero-offload H20 runtime & native-KV benchmark wrapper for Qwen-Image-2.1."""

    def __init__(
        self,
        pipe: Any,
        *,
        device: str | torch.device | None = None,
        model_path: str | Path | None = None,
        output_resolution: int | None = None,
        cpu_offload_prefix_bank: bool = False,
    ) -> None:
        self.pipe = pipe
        self.device = torch.device(device) if device is not None else self._infer_device(pipe)
        self.model_path = str(model_path) if model_path is not None else None
        self.output_resolution = output_resolution
        self.cpu_offload_prefix_bank = bool(cpu_offload_prefix_bank)

    @staticmethod
    def _infer_device(pipe: Any) -> torch.device:
        tr = getattr(pipe, "transformer", None)
        if tr is not None:
            for p in tr.parameters():
                return p.device
        dev = getattr(pipe, "device", None)
        if dev is not None:
            return torch.device(dev)
        return torch.device("cpu")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: str = "cuda:0",
        output_resolution: int | None = None,
        cpu_offload_prefix_bank: bool = False,
    ) -> Qwen21Runtime:
        pipe, load_meta = load_qwen21_pipeline(model_path, device=device)
        return cls(
            pipe,
            device=load_meta["device"],
            model_path=load_meta["model_path"],
            output_resolution=output_resolution,
            cpu_offload_prefix_bank=cpu_offload_prefix_bank,
        )

    def _prepare_rgba_refs(
        self,
        images: Sequence[Image.Image],
        resolution_mode: ResolutionMode = "native",
        *,
        image_hashes: Sequence[str] | None = None,
    ) -> tuple[
        list[Image.Image],
        list[torch.Tensor],
        list[tuple[int, int]],
        list[str],
        tuple[int, int],
        dict[str, Any],
    ]:
        """Convert refs to RGBA, preserve per-ref native resolution, and prepare VAE tensors."""
        mode = str(resolution_mode).strip().lower()
        if mode not in ("native", "512", "1024"):
            raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")
        if not images:
            raise ValueError("Qwen21Runtime requires at least one reference image")
        if image_hashes is not None and len(image_hashes) != len(images):
            raise ValueError(f"image_hashes len ({len(image_hashes)}) != images len ({len(images)})")

        img_proc = getattr(self.pipe, "image_processor", None)
        resize_fn = getattr(img_proc, "resize", None)
        preprocess_fn = getattr(img_proc, "preprocess", None)
        cond_rgba: list[Image.Image] = []
        vae_images: list[torch.Tensor] = []
        input_image_sizes: list[tuple[int, int]] = []
        orig_sizes: list[list[int]] = []
        aligned_sizes: list[list[int]] = []
        computed_hashes: list[str] = []

        for idx, raw_img in enumerate(images):
            rgba = raw_img if raw_img.mode == "RGBA" else raw_img.convert("RGBA")
            iw, ih = rgba.size
            orig_sizes.append([int(iw), int(ih)])

            if mode == "native":
                vw, vh = align_native_wh(iw, ih, multiple_of=32, max_area=None)
            else:
                target_area = float(int(mode) ** 2)
                ratio = float(iw) / float(max(1, ih))
                tw = math.sqrt(target_area * ratio)
                th = tw / max(ratio, 1e-6)
                vw, vh = align_native_wh(int(round(tw)), int(round(th)), multiple_of=32, max_area=None)

            input_image_sizes.append((int(vw), int(vh)))
            aligned_sizes.append([int(vw), int(vh)])

            if (vw, vh) == (iw, ih):
                resized = rgba
            elif callable(resize_fn):
                # CRITICAL: keyword width/height only; positional order in VaeImageProcessor is (height, width).
                resized = resize_fn(rgba, width=vw, height=vh)
                if resized.mode != "RGBA":
                    resized = resized.convert("RGBA")
            else:
                resized = rgba.resize((vw, vh), Image.Resampling.LANCZOS)

            if callable(preprocess_fn):
                vae_tensor = preprocess_fn(resized, width=vw, height=vh).unsqueeze(2)
            else:
                arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
                vae_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)

            cond_rgba.append(resized)
            vae_images.append(vae_tensor)
            if image_hashes is not None:
                computed_hashes.append(str(image_hashes[idx]))
            else:
                computed_hashes.append(rgb_sha256(resized))

        out_w, out_h = resolve_native_canvas(cond_rgba, multiple_of=32, max_area=None)
        if mode == "native":
            eff_out_res = self.output_resolution or int(round(math.sqrt(float(out_w * out_h))))
        else:
            eff_out_res = int(mode)

        geometry = {
            "resolution_mode": mode,
            "orig_ref_sizes_wh": orig_sizes,
            "ref_sizes_wh": aligned_sizes,
            "target_hw": [int(out_h), int(out_w)],
            "output_resolution": int(eff_out_res),
        }
        return cond_rgba, vae_images, input_image_sizes, computed_hashes, (int(out_w), int(out_h)), geometry

    def encode_prompt(
        self,
        *,
        image: Sequence[Image.Image] | Image.Image | None,
        prompt: str,
        device: str | torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Call ``pipe.encode_prompt(image=..., prompt=..., device=...)`` and unpack the 3-tuple."""
        dev = torch.device(device) if device is not None else self.device
        with torch.inference_mode():
            # Qwen-Image-2.1 has NO max_sequence_length argument and returns a 3-tuple.
            output = self.pipe.encode_prompt(image=image, prompt=prompt, device=dev)

        if isinstance(output, dict):
            return (
                output["prompt_embeds"],
                output.get("prompt_embeds_mask"),
                output.get("image_pad_mask"),
            )
        if isinstance(output, tuple | list):
            if not output:
                raise ValueError("pipe.encode_prompt returned an empty sequence")
            return (
                output[0],
                output[1] if len(output) > 1 else None,
                output[2] if len(output) > 2 else None,
            )
        return output, None, None

    def _run_generation(
        self,
        *,
        arm: str,
        prompt: str,
        images: Sequence[Image.Image],
        image_hashes: Sequence[str] | None,
        seed: int,
        steps: int,
        true_cfg_scale: float,
        negative_prompt: str | None,
        resolution_mode: ResolutionMode,
        output_type: str,
        use_kv_cache: bool,
        prefix_bank: Qwen21PrefixKVBank | None = None,
        capture_prefix_bank: Qwen21PrefixKVBank | None = None,
        enable_cross_hook: bool = False,
    ) -> tuple[Any, Qwen21PrefixKVBank | None, dict[str, Any]]:
        if output_type not in ("pil", "latent"):
            raise ValueError(f"output_type must be 'pil' or 'latent', got {output_type!r}")

        t_req0 = time.perf_counter()
        cond_rgba, vae_images, input_image_sizes, ref_hashes, (out_w, out_h), geometry = self._prepare_rgba_refs(
            images,
            resolution_mode=resolution_mode,
            image_hashes=image_hashes,
        )

        t_enc0 = time.perf_counter()
        pos_embeds, pos_mask, pos_pad_mask = self.encode_prompt(
            image=cond_rgba,
            prompt=prompt,
            device=self.device,
        )
        do_true_cfg = float(true_cfg_scale) > 1.0
        neg_embeds: torch.Tensor | None = None
        neg_mask: torch.Tensor | None = None
        neg_pad_mask: torch.Tensor | None = None
        if do_true_cfg:
            neg_embeds, neg_mask, neg_pad_mask = self.encode_prompt(
                image=cond_rgba,
                prompt=negative_prompt or "",
                device=self.device,
            )
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        encode_s = time.perf_counter() - t_enc0

        if cond_rgba and pos_pad_mask is None:
            raise ValueError("encode_prompt returned no image_pad_mask for condition images")
        if do_true_cfg and cond_rgba and neg_pad_mask is None:
            raise ValueError("negative encode_prompt returned no image_pad_mask for condition images")

        pos_embeds = pos_embeds.to(device=self.device)
        if pos_mask is not None:
            pos_mask = pos_mask.to(device=self.device)
        pos_pad_mask = pos_pad_mask.bool().to(device=self.device)
        if do_true_cfg and neg_embeds is not None and neg_pad_mask is not None:
            neg_embeds = neg_embeds.to(device=self.device, dtype=pos_embeds.dtype)
            if neg_mask is not None:
                neg_mask = neg_mask.to(device=self.device)
            neg_pad_mask = neg_pad_mask.bool().to(device=self.device)

        transformer = self.pipe.transformer
        tr_cfg = getattr(transformer, "config", None)
        if tr_cfg is not None and hasattr(tr_cfg, "in_channels"):
            num_channels_latents = int(tr_cfg.in_channels)
        else:
            num_channels_latents = int(getattr(transformer, "in_channels", 64))
        generator = torch.Generator("cpu").manual_seed(int(seed))

        with torch.inference_mode():
            latents, input_images_latents = self.pipe.prepare_latents(
                vae_images,
                1,
                num_channels_latents,
                out_h,
                out_w,
                pos_embeds.dtype,
                self.device,
                generator,
                None,
            )

        vae_sf = int(getattr(self.pipe, "vae_scale_factor", 16))
        img_shapes = [
            [
                *[(1, vh // vae_sf, vw // vae_sf) for vw, vh in input_image_sizes],
                (1, out_h // vae_sf, out_w // vae_sf),
            ]
        ]
        ref_token_counts = tuple((vh // vae_sf) * (vw // vae_sf) for vw, vh in input_image_sizes)

        def _append_target_slots(mask: torch.Tensor) -> torch.Tensor:
            return torch.cat([mask, mask.new_ones(mask.shape[0], latents.shape[1] // 4)], dim=1)

        image_pad_mask = _append_target_slots(pos_pad_mask)
        neg_image_pad_mask = _append_target_slots(neg_pad_mask) if (do_true_cfg and neg_pad_mask is not None) else None

        repeats = torch.where(image_pad_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        expanded_image_pad_mask = torch.repeat_interleave(image_pad_mask[0], repeats)
        image_ids, target_token_mask = transformer.build_token_metadata(expanded_image_pad_mask, img_shapes[0])
        prefix_len = int((~target_token_mask).sum().item())
        ref_end_positions = tuple(
            int((image_ids == idx).nonzero(as_tuple=True)[0][-1].item()) + 1 for idx in range(len(input_image_sizes))
        )

        calc_shift_fn, retrieve_ts_fn = _resolve_pipeline_helpers()
        sigmas = np.linspace(1.0, 1.0 / max(1, int(steps)), int(steps))
        sched_cfg = getattr(self.pipe.scheduler, "config", {})
        mu = calc_shift_fn(
            latents.shape[1],
            sched_cfg.get("base_image_seq_len", 256) if hasattr(sched_cfg, "get") else 256,
            sched_cfg.get("max_image_seq_len", 4096) if hasattr(sched_cfg, "get") else 4096,
            sched_cfg.get("base_shift", 0.5) if hasattr(sched_cfg, "get") else 0.5,
            sched_cfg.get("max_shift", 1.15) if hasattr(sched_cfg, "get") else 1.15,
        )
        timesteps, _ = retrieve_ts_fn(self.pipe.scheduler, int(steps), self.device, sigmas=sigmas, mu=mu)
        if hasattr(self.pipe.scheduler, "set_begin_index"):
            self.pipe.scheduler.set_begin_index(0)

        num_blocks = len(transformer.transformer_blocks)
        causal_condition = bool(getattr(tr_cfg, "causal_condition", False))
        cache_enabled = bool(use_kv_cache and causal_condition)
        kv_cache_cls = _resolve_kv_cache_cls(transformer)
        cond_cache = kv_cache_cls(num_blocks) if cache_enabled else None
        neg_cache = kv_cache_cls(num_blocks) if (cache_enabled and do_true_cfg) else None

        is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        hook_session: _CrossPrefixHookSession | None = None
        restore_hook: Callable[..., Qwen21PrefixKVBank | None] | None = None
        count_handle: Any = None
        updated_bank: Qwen21PrefixKVBank | None = None
        denoise_ok = False
        denoise_s = 0.0
        bank_build_s = 0.0
        t_denoise0 = time.perf_counter()
        try:
            if enable_cross_hook or capture_prefix_bank is not None:
                hook_session, restore_hook = _install_qwen21_cross_prefix_hook(
                    transformer,
                    prefix_bank=prefix_bank if enable_cross_hook else None,
                    new_ref_hashes=ref_hashes,
                    new_ref_token_counts=ref_token_counts,
                    ref_end_positions=ref_end_positions,
                    prefix_len=prefix_len,
                    image_ids=image_ids,
                    cond_cache=cond_cache,
                    cpu_offload_bank=self.cpu_offload_prefix_bank,
                )

            # Lightweight block-0 counter when no cross-prefix hook is attached (NoKV / NativeKV)
            q_count = {"q_tokens_computed_total": 0, "steps_executed": 0, "reused_intra_kv_tokens": 0}
            if hook_session is None and getattr(transformer, "transformer_blocks", None):
                def _count_pre_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    del module
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    kv_m = kwargs.get("kv_cache_mode", args[6] if len(args) > 6 else None)
                    if isinstance(hs, torch.Tensor):
                        q_count["q_tokens_computed_total"] += int(hs.shape[1])
                        q_count["steps_executed"] += 1
                        if kv_m == "cached":
                            q_count["reused_intra_kv_tokens"] += prefix_len

                count_handle = transformer.transformer_blocks[0].register_forward_pre_hook(
                    _count_pre_hook, with_kwargs=True
                )

            cache_ctx_fn = getattr(transformer, "cache_context", None)
            t_denoise0 = time.perf_counter()
            with torch.inference_mode():
                for step_idx, t in enumerate(timesteps):
                    kv_mode = (
                        "extract"
                        if (cache_enabled and step_idx == 0)
                        else ("cached" if cache_enabled else None)
                    )
                    latent_model_input = (
                        torch.cat([input_images_latents, latents], dim=1)
                        if input_images_latents is not None
                        else latents
                    )
                    timestep = t.expand(latents.shape[0]).to(latents.dtype)
                    ctx = cache_ctx_fn("cond") if callable(cache_ctx_fn) else nullcontext()
                    with ctx:
                        noise_pred = transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            encoder_hidden_states=pos_embeds,
                            encoder_hidden_states_mask=pos_mask,
                            img_shapes=img_shapes,
                            img_mask=image_pad_mask,
                            kv_cache=cond_cache,
                            kv_cache_mode=kv_mode,
                            return_dict=False,
                        )[0]
                    noise_pred = noise_pred[:, -latents.size(1) :]

                    if do_true_cfg and neg_embeds is not None and neg_image_pad_mask is not None:
                        neg_ctx = cache_ctx_fn("uncond") if callable(cache_ctx_fn) else nullcontext()
                        with neg_ctx:
                            neg_noise_pred = transformer(
                                hidden_states=latent_model_input,
                                timestep=timestep / 1000,
                                encoder_hidden_states=neg_embeds,
                                encoder_hidden_states_mask=neg_mask,
                                img_shapes=img_shapes,
                                img_mask=neg_image_pad_mask,
                                kv_cache=neg_cache,
                                kv_cache_mode=kv_mode,
                                return_dict=False,
                            )[0]
                        neg_noise_pred = neg_noise_pred[:, -latents.size(1) :]
                        noise_pred = neg_noise_pred + float(true_cfg_scale) * (noise_pred - neg_noise_pred)

                    latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if is_cuda:
                torch.cuda.synchronize(self.device)
            denoise_s = time.perf_counter() - t_denoise0
            denoise_ok = True
        finally:
            if count_handle is not None:
                count_handle.remove()
            if restore_hook is not None:
                t_bank0 = time.perf_counter()
                updated_bank = restore_hook(build_bank=denoise_ok)
                bank_build_s = time.perf_counter() - t_bank0

        # Release denoising caches & embeddings before VAE decode to cut peak VRAM.
        cond_cache = None
        neg_cache = None
        input_images_latents = None
        pos_embeds = None
        neg_embeds = None
        pos_mask = None
        neg_mask = None
        pos_pad_mask = None
        neg_pad_mask = None
        image_pad_mask = None
        neg_image_pad_mask = None
        image_ids = None
        target_token_mask = None
        vae_images = None
        if is_cuda:
            torch.cuda.empty_cache()

        t_dec0 = time.perf_counter()
        if output_type == "latent":
            result_obj: Any = latents
        else:
            with torch.inference_mode():
                unpacked = self.pipe._unpack_latents(latents, out_h, out_w, vae_sf)
                vae_dtype = getattr(self.pipe.vae, "dtype", None)
                if vae_dtype is None:
                    vae_dtype = next((p.dtype for p in self.pipe.vae.parameters()), unpacked.dtype)
                unpacked = unpacked.to(vae_dtype)
                vae_cfg = self.pipe.vae.config
                latents_mean = (
                    torch.tensor(vae_cfg.latents_mean)
                    .view(1, vae_cfg.z_dim, 1, 1, 1)
                    .to(unpacked.device, unpacked.dtype)
                )
                latents_std = (
                    torch.tensor(vae_cfg.latents_std)
                    .view(1, vae_cfg.z_dim, 1, 1, 1)
                    .to(unpacked.device, unpacked.dtype)
                )
                unpacked = unpacked * latents_std + latents_mean
                decoded = self.pipe.vae.decode(unpacked, return_dict=False)[0][:, :, 0]
                result_obj = self.pipe.image_processor.postprocess(decoded, output_type=output_type)[0]

        if is_cuda:
            torch.cuda.synchronize(self.device)
        vae_decode_s = time.perf_counter() - t_dec0
        total_s = time.perf_counter() - t_req0
        peak_vram_mib = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0) if is_cuda else 0.0

        if capture_prefix_bank is not None and updated_bank is not None:
            capture_prefix_bank.clear()
            capture_prefix_bank.ref_hashes = updated_bank.ref_hashes
            capture_prefix_bank.ref_token_counts = updated_bank.ref_token_counts
            capture_prefix_bank.ref_end_positions = updated_bank.ref_end_positions
            capture_prefix_bank.prefix_joint_hs = updated_bank.prefix_joint_hs
            capture_prefix_bank.layer_kv.update(updated_bank.layer_kv)
            capture_prefix_bank.vae_ref_latents.update(updated_bank.vae_ref_latents)
            capture_prefix_bank.prefix_metadata.update(updated_bank.prefix_metadata)
            returned_bank: Qwen21PrefixKVBank | None = capture_prefix_bank
        else:
            returned_bank = updated_bank

        rgb_hash = rgb_sha256(result_obj) if output_type == "pil" else None

        if hook_session is not None:
            hook_mode = hook_session.hook_mode
            hook_reason = hook_session.reason
            mech_valid = hook_session.mechanism_valid
            common_refs = hook_session.n_shared_refs
            common_toks = hook_session.n_shared_tokens
            reuse_ratio = hook_session.reusable_prefix_ratio
            reuse_ratio_eff = hook_session.reusable_prefix_ratio_effective
            shared_end = hook_session.shared_prefix_end
            vlm_exact = hook_session.vlm_prefix_exact_match
            hs_diff = hook_session.prefix_hs_max_diff
            fb_reason = hook_session.prefix_fallback_reason
            compute_stats = {
                "q_tokens_computed_total": int(hook_session.q_tokens_computed_total),
                "steps_executed": int(hook_session.steps_executed),
                "reused_cross_prefix_tokens": int(hook_session.reused_cross_prefix_tokens),
                "reused_intra_kv_tokens": int(hook_session.reused_intra_kv_tokens),
            }
        else:
            hook_mode = "disabled"
            hook_reason = None
            mech_valid = True
            common_refs = 0
            common_toks = 0
            reuse_ratio = 0.0
            reuse_ratio_eff = 0.0
            shared_end = 0
            vlm_exact = True
            hs_diff = 0.0
            fb_reason = None
            compute_stats = {
                "q_tokens_computed_total": int(q_count["q_tokens_computed_total"]),
                "steps_executed": int(q_count["steps_executed"]),
                "reused_cross_prefix_tokens": 0,
                "reused_intra_kv_tokens": int(q_count["reused_intra_kv_tokens"]),
            }

        bank_bytes = returned_bank.total_bytes() if returned_bank is not None else 0
        stats: dict[str, Any] = {
            "arm": arm,
            "use_kv_cache": bool(use_kv_cache),
            "true_cfg_scale": float(true_cfg_scale),
            "steps": int(steps),
            "seed": int(seed),
            "ref_hashes": list(ref_hashes),
            "ref_token_counts": list(ref_token_counts),
            "ref_end_positions": list(ref_end_positions),
            "prefix_len": int(prefix_len),
            "common_prefix_refs": int(common_refs),
            "common_prefix_tokens": int(common_toks),
            "reusable_prefix_ratio": float(reuse_ratio),
            "reusable_prefix_ratio_effective": float(reuse_ratio_eff),
            "shared_prefix_end": int(shared_end),
            "vlm_prefix_exact_match": bool(vlm_exact),
            "prefix_hs_max_diff": float(hs_diff),
            "prefix_fallback_reason": fb_reason,
            "cross_prefix_hook_mode": hook_mode,
            "cross_prefix_reason": hook_reason,
            "prefix_kv_bytes": int(bank_bytes),
            "mechanism_valid": bool(mech_valid),
            "timings": {
                "encode_prompt_s": float(encode_s),
                "denoise_s": float(denoise_s),
                "bank_build_s": float(bank_build_s),
                "vae_decode_s": float(vae_decode_s),
                "total_request_s": float(total_s),
            },
            "geometry": geometry,
            "peak_vram_mib": float(peak_vram_mib),
            "peak_vram_scope": "denoise_and_vae_decode",
            "rgb_sha256": rgb_hash,
            "transformer_compute_stats": compute_stats,
        }
        return result_obj, returned_bank, stats

    def generate_no_kv(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        image_hashes: Sequence[str] | None = None,
        seed: int = 0,
        steps: int = 20,
        true_cfg_scale: float = 1.0,
        negative_prompt: str | None = None,
        resolution_mode: ResolutionMode = "native",
        output_type: str = "pil",
    ) -> tuple[Any, Qwen21PrefixKVBank | None, dict[str, Any]]:
        """Run ``Qwen21-NoKV`` baseline (``use_kv_cache=False``)."""
        return self._run_generation(
            arm="Qwen21-NoKV",
            prompt=prompt,
            images=images,
            image_hashes=image_hashes,
            seed=seed,
            steps=steps,
            true_cfg_scale=true_cfg_scale,
            negative_prompt=negative_prompt,
            resolution_mode=resolution_mode,
            output_type=output_type,
            use_kv_cache=False,
            prefix_bank=None,
            capture_prefix_bank=None,
            enable_cross_hook=False,
        )

    def generate_native_kv(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        image_hashes: Sequence[str] | None = None,
        seed: int = 0,
        steps: int = 20,
        true_cfg_scale: float = 1.0,
        negative_prompt: str | None = None,
        resolution_mode: ResolutionMode = "native",
        output_type: str = "pil",
        capture_prefix_bank: Qwen21PrefixKVBank | None = None,
    ) -> tuple[Any, Qwen21PrefixKVBank | None, dict[str, Any]]:
        """Run ``Qwen21-NativeKV`` (``use_kv_cache=True``) with optional prefix KV capture."""
        return self._run_generation(
            arm="Qwen21-NativeKV",
            prompt=prompt,
            images=images,
            image_hashes=image_hashes,
            seed=seed,
            steps=steps,
            true_cfg_scale=true_cfg_scale,
            negative_prompt=negative_prompt,
            resolution_mode=resolution_mode,
            output_type=output_type,
            use_kv_cache=True,
            prefix_bank=None,
            capture_prefix_bank=capture_prefix_bank,
            enable_cross_hook=False,
        )

    def generate_cross_round_prefix_kv(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        image_hashes: Sequence[str] | None = None,
        prefix_bank: Qwen21PrefixKVBank | None = None,
        seed: int = 0,
        steps: int = 20,
        true_cfg_scale: float = 1.0,
        negative_prompt: str | None = None,
        resolution_mode: ResolutionMode = "native",
        output_type: str = "pil",
    ) -> tuple[Any, Qwen21PrefixKVBank, dict[str, Any]]:
        """Run ``Qwen21-CrossRoundPrefixKV``, reusing leading causal reference prefix K/V."""
        out, updated_bank, stats = self._run_generation(
            arm="Qwen21-CrossRoundPrefixKV",
            prompt=prompt,
            images=images,
            image_hashes=image_hashes,
            seed=seed,
            steps=steps,
            true_cfg_scale=true_cfg_scale,
            negative_prompt=negative_prompt,
            resolution_mode=resolution_mode,
            output_type=output_type,
            use_kv_cache=True,
            prefix_bank=prefix_bank,
            capture_prefix_bank=None,
            enable_cross_hook=True,
        )
        assert updated_bank is not None
        return out, updated_bank, stats


def _image_max_abs_diff(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute max absolute difference in normalized ``[0, 1]`` RGB float32 space."""
    a = np.asarray(img_a.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(img_b.convert("RGB"), dtype=np.float32) / 255.0
    if a.shape != b.shape:
        raise ValueError(f"Image shape mismatch: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b)))


def run_qwen21_prompt_change_pair(
    rt: Qwen21Runtime,
    *,
    images: Sequence[Image.Image],
    image_hashes: Sequence[str] | None = None,
    prompt_r1: str,
    prompt_r2: str,
    seed: int = 0,
    steps: int = 20,
    resolution_mode: ResolutionMode = "native",
) -> dict[str, Any]:
    """Benchmark R1->R2 prompt change across NoKV, NativeKV, and CrossRoundPrefixKV."""
    r1_bank = Qwen21PrefixKVBank()
    _, r1_bank, r1_stats = rt.generate_native_kv(
        prompt=prompt_r1,
        images=images,
        image_hashes=image_hashes,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
        capture_prefix_bank=r1_bank,
    )

    img_nokv, _, stats_nokv = rt.generate_no_kv(
        prompt=prompt_r2,
        images=images,
        image_hashes=image_hashes,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    img_native, _, stats_native = rt.generate_native_kv(
        prompt=prompt_r2,
        images=images,
        image_hashes=image_hashes,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    img_cross, r2_bank, stats_cross = rt.generate_cross_round_prefix_kv(
        prompt=prompt_r2,
        images=images,
        image_hashes=image_hashes,
        prefix_bank=r1_bank,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )

    diff_native_vs_nokv = _image_max_abs_diff(img_nokv, img_native)
    diff_cross_vs_native = _image_max_abs_diff(img_native, img_cross)
    cross_metrics = compute_image_metrics(img_native, img_cross, json_safe_psnr_cap=999.0)

    t_nokv = max(float(stats_nokv["timings"]["total_request_s"]), 1e-9)
    t_native = max(float(stats_native["timings"]["total_request_s"]), 1e-9)
    t_cross = max(float(stats_cross["timings"]["total_request_s"]), 1e-9)

    return {
        "prompt_r1": prompt_r1,
        "prompt_r2": prompt_r2,
        "max_abs_diff_native_vs_nokv": diff_native_vs_nokv,
        "max_abs_diff_cross_vs_native": diff_cross_vs_native,
        "psnr_cross_vs_native": float(cross_metrics["psnr"]),
        "exact_rgb_match_cross_vs_native": bool(cross_metrics["exact_rgb_match"]),
        "e2e_speedup_native_vs_nokv": float(t_nokv / t_native),
        "e2e_speedup_cross_vs_nokv": float(t_nokv / t_cross),
        "e2e_speedup_cross_vs_native": float(t_native / t_cross),
        "common_prefix_refs": int(stats_cross["common_prefix_refs"]),
        "common_prefix_tokens": int(stats_cross["common_prefix_tokens"]),
        "reusable_prefix_ratio": float(stats_cross["reusable_prefix_ratio"]),
        "r1_prefix_bytes": int(r1_bank.total_bytes()) if r1_bank is not None else 0,
        "r2_prefix_bytes": int(r2_bank.total_bytes()),
        "r1_stats": r1_stats,
        "nokv_stats": stats_nokv,
        "native_stats": stats_native,
        "cross_stats": stats_cross,
    }


def run_qwen21_swap_prefix_probe(
    rt: Qwen21Runtime,
    *,
    refs_base: Sequence[Image.Image],
    refs_tail_swap: Sequence[Image.Image],
    refs_head_swap: Sequence[Image.Image],
    prompt: str,
    seed: int = 0,
    steps: int = 20,
    resolution_mode: ResolutionMode = "native",
) -> dict[str, Any]:
    """Verify causal prefix hit rates (0.5 vs 0.0) and numerical parity on tail vs head swaps."""
    base_bank = Qwen21PrefixKVBank()
    _, base_bank, base_stats = rt.generate_native_kv(
        prompt=prompt,
        images=refs_base,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
        capture_prefix_bank=base_bank,
    )

    img_tail_native, _, tail_native_stats = rt.generate_native_kv(
        prompt=prompt,
        images=refs_tail_swap,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    img_tail_cross, _, tail_cross_stats = rt.generate_cross_round_prefix_kv(
        prompt=prompt,
        images=refs_tail_swap,
        prefix_bank=base_bank,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    tail_metrics = compute_image_metrics(img_tail_native, img_tail_cross, json_safe_psnr_cap=999.0)
    tail_diff = _image_max_abs_diff(img_tail_native, img_tail_cross)

    img_head_native, _, head_native_stats = rt.generate_native_kv(
        prompt=prompt,
        images=refs_head_swap,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    img_head_cross, _, head_cross_stats = rt.generate_cross_round_prefix_kv(
        prompt=prompt,
        images=refs_head_swap,
        prefix_bank=base_bank,
        seed=seed,
        steps=steps,
        resolution_mode=resolution_mode,
    )
    head_metrics = compute_image_metrics(img_head_native, img_head_cross, json_safe_psnr_cap=999.0)
    head_diff = _image_max_abs_diff(img_head_native, img_head_cross)

    tail_ratio = float(tail_cross_stats["reusable_prefix_ratio"])
    head_ratio = float(head_cross_stats["reusable_prefix_ratio"])
    return {
        "prompt": prompt,
        "base_stats": base_stats,
        "tail_swap": {
            "common_prefix_refs": int(tail_cross_stats["common_prefix_refs"]),
            "common_prefix_tokens": int(tail_cross_stats["common_prefix_tokens"]),
            "reusable_prefix_ratio": tail_ratio,
            "max_abs_diff_cross_vs_native": tail_diff,
            "psnr_cross_vs_native": float(tail_metrics["psnr"]),
            "exact_rgb_match": bool(tail_metrics["exact_rgb_match"]),
            "native_stats": tail_native_stats,
            "cross_stats": tail_cross_stats,
        },
        "head_swap": {
            "common_prefix_refs": int(head_cross_stats["common_prefix_refs"]),
            "common_prefix_tokens": int(head_cross_stats["common_prefix_tokens"]),
            "reusable_prefix_ratio": head_ratio,
            "max_abs_diff_cross_vs_native": head_diff,
            "psnr_cross_vs_native": float(head_metrics["psnr"]),
            "exact_rgb_match": bool(head_metrics["exact_rgb_match"]),
            "native_stats": head_native_stats,
            "cross_stats": head_cross_stats,
        },
        "tail_swap_prefix_hit_ratio": tail_ratio,
        "head_swap_prefix_hit_ratio": head_ratio,
        "prefix_ordering_verified": bool(tail_ratio > head_ratio and head_ratio == 0.0),
    }


# ---------------------------------------------------------------------------
# Official-Contract CPU Mock Pipeline (Parity, Native Differing-Area & Prefix)
# ---------------------------------------------------------------------------


def _mock_prefix_segments(image_ids: torch.Tensor, prefix_len: int) -> list[tuple[int, int, bool]]:
    prefix_ids = image_ids[:prefix_len].tolist()
    segments: list[tuple[int, int, bool]] = []
    start = 0
    for index in range(1, prefix_len + 1):
        if index == prefix_len or prefix_ids[index] != prefix_ids[start]:
            segments.append((start, index, prefix_ids[start] < 0))
            start = index
    return segments


def _mock_select_modulation_rows(params: torch.Tensor, target_token_mask: torch.Tensor | None) -> torch.Tensor:
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)


class _MockQwen21AttnProcessor:
    """Official-contract SDPA processor supporting ``(B, L_prefix, H, D)`` KV caching & ``segments``."""

    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: _MockQwen21Attention,
        hidden_states: torch.Tensor,
        attention_mask: Any | None = None,
        rotary_emb: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query).to(value.dtype)
        key = attn.norm_k(key).to(value.dtype)

        if rotary_emb is not None:
            query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
            key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)

        if layer_cache is not None:
            if kv_cache_mode == "extract" and cache_write_slice is not None:
                layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
            elif kv_cache_mode == "cached":
                cached_k, cached_v = layer_cache.get()
                key = torch.cat([cached_k, key], dim=1)
                value = torch.cat([cached_v, value], dim=1)

        seq_len_q = int(query.shape[1])
        if segments is None:
            out = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0)
        else:
            prefix_len = segments[-1][1] if segments else 0
            outputs: list[torch.Tensor] = []
            for start, end, is_text in segments:
                seg_mask = None
                if is_text:
                    seg_len = end - start
                    seg_mask = torch.cat(
                        [
                            torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                            torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                        ],
                        dim=1,
                    )[None, None]
                if key_valid is not None:
                    seg_kv_valid = key_valid[:, None, None, :end]
                    seg_mask = seg_kv_valid if seg_mask is None else (seg_mask & seg_kv_valid)
                outputs.append(
                    dispatch_attention_fn(
                        query[:, start:end],
                        key[:, :end],
                        value[:, :end],
                        attn_mask=seg_mask,
                        dropout_p=0.0,
                    )
                )
            outputs.append(
                dispatch_attention_fn(
                    query[:, prefix_len:],
                    key,
                    value,
                    attn_mask=None if key_valid is None else key_valid[:, None, None, :],
                    dropout_p=0.0,
                )
            )
            out = torch.cat(outputs, dim=1)

        out = out[:, :seq_len_q].flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


class _MockQwen21Attention(nn.Module):
    """Attention module mirroring ``QwenImage21Attention`` projection & norm layout."""

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads = heads
        self.inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=False), nn.Dropout(0.0)])
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)
        self.processor: Any = _MockQwen21AttnProcessor()

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.processor(self, hidden_states, **kwargs)


class _MockQwen21TransformerBlock(nn.Module):
    """Single-stream block mirroring ``QwenImage21TransformerBlock`` modulation & forward signature."""

    def __init__(self, dim: int, num_heads: int, dim_head: int, mlp_ratio: int = 3, eps: float = 1e-6) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = _MockQwen21Attention(dim=dim, heads=num_heads, dim_head=dim_head, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio, bias=False),
            nn.SiLU(),
            nn.Linear(dim * mlp_ratio, dim, bias=False),
        )

    def _modulate(
        self,
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _mock_select_modulation_rows(scale, target_token_mask)
        gate = _mock_select_modulation_rows(gate, target_token_mask)
        return hidden_states * (1 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        attention_mask: Any | None = None,
        target_token_mask: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)
        img_mod, img_gate1 = self._modulate(self.img_norm1(hidden_states), mod1, target_token_mask)
        attn_out = self.attn(
            hidden_states=img_mod,
            attention_mask=attention_mask,
            rotary_emb=rotary_emb,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            cache_write_slice=cache_write_slice,
            segments=segments,
            key_valid=key_valid,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_out
        img_mod2, img_gate2 = self._modulate(self.img_norm2(hidden_states), mod2, target_token_mask)
        return hidden_states + img_gate2.tanh() * self.img_mlp(img_mod2)


class _MockQwen21AdaNormOut(nn.Module):
    """Final adaptive norm mirroring ``QwenImage21AdaLayerNormContinuous``."""

    def __init__(self, embedding_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _mock_select_modulation_rows(scale, target_token_mask)
        return self.norm(hidden_states) * (1 + scale)


class _MockQwen21Rope(nn.Module):
    """3-axis (frame, height, width) rotary embedding mirroring ``QwenImage21Rope``."""

    def __init__(self, theta: int, axes_dim: list[int]) -> None:
        super().__init__()
        pos_index = torch.arange(2048)
        neg_index = torch.arange(512).flip(0) * -1 - 1
        self.freqs = [
            torch.cat([self._rope_params(pos_index, dim, theta), self._rope_params(neg_index, dim, theta)], dim=0)
            for dim in axes_dim
        ]

    @staticmethod
    def _rope_params(index: torch.Tensor, dim: int, theta: int = 10000) -> torch.Tensor:
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        self.freqs = [freq.to(device) for freq in self.freqs]
        frame_idx, height_idx, width_idx = [], [], []
        img_h_idx, img_w_idx = [], []
        cursor, position = 0, 0
        total_len = int(image_pad_mask.shape[-1])
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_idx.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_idx.extend([position] * (height * width))
            position += max(height, width)

            img_h_idx.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            img_w_idx.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])

        if cursor < total_len:
            frame_idx.extend(range(position, position + total_len - cursor))

        frame_t = torch.tensor(frame_idx, dtype=torch.long, device=device)
        height_t = frame_t.clone()
        width_t = frame_t.clone()
        height_t[image_pad_mask] = torch.tensor(img_h_idx, dtype=torch.long, device=device)
        width_t[image_pad_mask] = torch.tensor(img_w_idx, dtype=torch.long, device=device)
        return torch.cat([self.freqs[0][frame_t], self.freqs[1][height_t], self.freqs[2][width_t]], dim=-1)


def _split_axes_rope(head_dim: int) -> list[int]:
    if head_dim < 6 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and >= 6 for 3-axis RoPE, got {head_dim}")
    ax0 = max(2, ((head_dim // 8) // 2) * 2)
    rem = head_dim - ax0
    ax1 = max(2, ((rem // 2) // 2) * 2)
    ax2 = rem - ax1
    if ax2 < 2:
        ax1 -= 2
        ax2 += 2
    return [ax0, ax1, ax2]


class _MockQwen21Transformer(nn.Module):
    """Official-contract single-stream DiT mock with interleaved ``img_mask`` and ``QwenImage21KVCache``."""

    is_mock_qwen21_transformer = True

    def __init__(
        self,
        *,
        num_layers: int = 3,
        hidden_dim: int = 32,
        num_heads: int = 2,
        in_channels: int = 16,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        head_dim = hidden_dim // num_heads
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.inner_dim = int(hidden_dim)
        self.config = SimpleNamespace(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_layers=int(num_layers),
            causal_condition=True,
        )
        self.pos_embed = _MockQwen21Rope(theta=10000, axes_dim=_split_axes_rope(head_dim))
        self.time_text_embed = nn.Linear(1, hidden_dim, bias=True)
        self.txt_in = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.img_in = nn.Linear(self.in_channels, hidden_dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 4 * hidden_dim, bias=False))
        self.transformer_blocks = nn.ModuleList(
            [_MockQwen21TransformerBlock(hidden_dim, num_heads, head_dim) for _ in range(num_layers)]
        )
        self.norm_out = _MockQwen21AdaNormOut(hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, self.out_channels, bias=False)

    def cache_context(self, name: str) -> Any:
        del name
        return nullcontext()

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
        block_lengths = [math.prod(shape) for shape in img_shapes]
        if sum(block_lengths) != image_positions.numel():
            raise ValueError(
                f"img_shapes accounts for {sum(block_lengths)} image tokens but image_pad_mask marks "
                f"{image_positions.numel()}."
            )
        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        block_ids = torch.repeat_interleave(
            torch.arange(len(block_lengths), device=image_pad_mask.device),
            torch.tensor(block_lengths, device=image_pad_mask.device),
        )
        image_ids[image_positions] = block_ids
        target_token_mask = torch.zeros_like(image_pad_mask, dtype=torch.bool)
        target_token_mask[image_positions[-block_lengths[-1] :]] = True
        return image_ids, target_token_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        kv_cache: QwenImage21KVCache | None = None,
        kv_cache_mode: str | None = None,
        return_dict: bool = True,
    ) -> tuple[torch.Tensor] | dict[str, torch.Tensor]:
        del attention_kwargs
        batch_size = hidden_states.shape[0]
        if kv_cache is not None and kv_cache_mode not in ("extract", "cached"):
            raise ValueError(f"kv_cache_mode must be 'extract' or 'cached', got {kv_cache_mode!r}")

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        repeats = torch.where(img_mask.bool(), _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0].bool(), repeats)
        target_tokens = math.prod(img_shapes[0][-1])

        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(batch_size, target_tokens // 4, encoder_hidden_states.shape[2]),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)
        image_ids, target_token_mask = self.build_token_metadata(image_pad_mask, img_shapes[0])

        timestep = torch.cat(
            [timestep.to(hidden_states.dtype), timestep.new_zeros(1, dtype=hidden_states.dtype)], dim=0
        )
        modulation_mask = target_token_mask
        temb = self.time_text_embed(timestep.unsqueeze(-1))
        modulation = self.modulation(temb)

        joint_key_valid = None
        if encoder_hidden_states_mask is not None:
            joint_key_valid = torch.ones(
                batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=hidden_states.device
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]].bool()
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

        prefix_len = int((~target_token_mask).sum())
        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
            attention_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :]
            cache_write_slice = None
            block_segments, block_key_valid = None, None
        else:
            attention_mask = None
            block_segments = _mock_prefix_segments(image_ids, prefix_len)
            cache_write_slice = slice(0, prefix_len) if kv_cache_mode == "extract" else None
            block_key_valid = joint_key_valid

        for idx_blk, blk in enumerate(self.transformer_blocks):
            layer_cache = kv_cache.get_layer(idx_blk) if kv_cache is not None else None
            joint_hidden_states = blk(
                hidden_states=joint_hidden_states,
                modulation=modulation,
                rotary_emb=rotary_emb,
                attention_mask=attention_mask,
                target_token_mask=modulation_mask,
                layer_cache=layer_cache,
                kv_cache_mode=kv_cache_mode,
                cache_write_slice=cache_write_slice,
                segments=block_segments,
                key_valid=block_key_valid,
            )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        output = self.proj_out(joint_hidden_states)
        if not return_dict:
            return (output,)
        return {"sample": output}


class _MockScheduler:
    """Euler flow-match scheduler matching diffusers ``FlowMatchEulerDiscreteScheduler`` interface."""

    def __init__(self) -> None:
        self.config = {
            "base_image_seq_len": 256,
            "max_image_seq_len": 4096,
            "base_shift": 0.5,
            "max_shift": 1.15,
        }
        self.order = 1
        self.timesteps = torch.empty(0)
        self.sigmas = torch.empty(0)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: Any | None = None,
        mu: float | None = None,
    ) -> None:
        del mu
        if sigmas is None:
            n = max(1, int(num_inference_steps or 20))
            sig_arr = np.linspace(1.0, 1.0 / float(n), n, dtype=np.float32)
        else:
            sig_arr = np.asarray(sigmas, dtype=np.float32)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.sigmas = torch.from_numpy(np.concatenate([sig_arr, [0.0]])).to(device=dev)
        self.timesteps = (torch.from_numpy(sig_arr).to(device=dev) * 1000.0).to(dtype=torch.float32)

    def set_begin_index(self, begin_index: int = 0) -> None:
        del begin_index

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        *,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor]:
        del return_dict
        idx = int((self.timesteps - timestep).abs().argmin().item())
        dt = self.sigmas[idx + 1] - self.sigmas[idx]
        next_sample = sample + dt * model_output
        return (next_sample,)


class _MockVAE(nn.Module):
    """Spatial 16x mock VAE matching ``AutoencoderKLQwenImage21`` encode/decode contract."""

    def __init__(self, z_dim: int = 16) -> None:
        super().__init__()
        self.dtype = torch.float32
        self.config = SimpleNamespace(
            z_dim=int(z_dim),
            latents_mean=[0.0] * int(z_dim),
            latents_std=[1.0] * int(z_dim),
        )
        self.enc_proj = nn.Conv2d(4, int(z_dim), kernel_size=1, bias=False)
        self.dec_proj = nn.Conv2d(int(z_dim), 3, kernel_size=1, bias=False)

    def encode(self, x: torch.Tensor) -> Any:
        # x: (B, 4, 1, H, W)
        pooled = F.avg_pool2d(x[:, :, 0], kernel_size=16, stride=16)
        lat = self.enc_proj(pooled).unsqueeze(2)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

    def decode(self, latents: torch.Tensor, *, return_dict: bool = False) -> tuple[torch.Tensor]:
        del return_dict
        # latents: (B, z_dim, 1, H//16, W//16)
        proj = torch.tanh(self.dec_proj(latents[:, :, 0]))
        up = F.interpolate(proj, scale_factor=16, mode="bilinear", align_corners=False)
        return (up.unsqueeze(2),)


class _MockImageProcessor:
    """Mimics ``VaeImageProcessor`` resize (height-first positional), preprocess, and postprocess."""

    def resize(self, image: Image.Image, height: int, width: int) -> Image.Image:
        return image.resize((int(width), int(height)), Image.Resampling.LANCZOS)

    def preprocess(self, image: Image.Image, height: int, width: int) -> torch.Tensor:
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        if rgba.size != (int(width), int(height)):
            rgba = rgba.resize((int(width), int(height)), Image.Resampling.LANCZOS)
        arr = np.asarray(rgba, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    def postprocess(self, image: torch.Tensor, output_type: str = "pil") -> list[Image.Image]:
        del output_type
        out: list[Image.Image] = []
        for idx in range(image.shape[0]):
            arr = (
                ((image[idx].permute(1, 2, 0) * 0.5 + 0.5).clamp(0.0, 1.0).cpu().numpy() * 255.0)
                .round()
                .astype(np.uint8)
            )
            out.append(Image.fromarray(arr))
        return out


class _MockQwen21Pipeline:
    """Self-contained CPU PyTorch mock matching ``QwenImage21Pipeline``'s exact contract."""

    is_mock_qwen21 = True

    def __init__(
        self,
        *,
        num_layers: int = 3,
        hidden_dim: int = 32,
        num_heads: int = 2,
        ref_tokens_per_img: int = 4,
        noisy_tokens: int = 4,
    ) -> None:
        del ref_tokens_per_img, noisy_tokens
        self.device = torch.device("cpu")
        self.vae_scale_factor = 16
        self.latent_channels = 16
        self.hidden_dim = int(hidden_dim)
        self.image_processor = _MockImageProcessor()
        self.scheduler = _MockScheduler()

        gen = torch.Generator("cpu").manual_seed(20261230)
        torch.manual_seed(20261230)
        self.transformer = _MockQwen21Transformer(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            in_channels=self.latent_channels,
        ).eval()
        self.vae = _MockVAE(z_dim=self.latent_channels).eval()
        self.text_encoder = nn.Identity()
        with torch.no_grad():
            for mod in (self.transformer, self.vae):
                for p in mod.parameters():
                    if p.ndim >= 2:
                        p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08)

    def encode_prompt(
        self,
        *,
        image: Sequence[Image.Image] | Image.Image | None = None,
        prompt: str | None = None,
        device: str | torch.device | None = None,
        prompt_embeds: torch.Tensor | None = None,
        prompt_embeds_mask: torch.Tensor | None = None,
        image_pad_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del kwargs
        dev = torch.device(device) if device is not None else self.device
        imgs = [image] if isinstance(image, Image.Image) else list(image or [])

        if prompt_embeds is not None:
            if imgs and image_pad_mask is None:
                raise ValueError(
                    "Mock QwenImage21Pipeline requires image_pad_mask when prompt_embeds and image are supplied"
                )
            return prompt_embeds, prompt_embeds_mask, image_pad_mask

        # Deterministic interleaved sequence: [sys_text, ref_0_slots, sep, ref_1_slots, ..., prompt_text]
        sys_gen = torch.Generator("cpu").manual_seed(111111)
        sys_emb = torch.randn((1, 2, self.hidden_dim), generator=sys_gen, dtype=torch.float32)

        parts = [sys_emb]
        mask_parts = [torch.zeros((1, 2), dtype=torch.bool)]
        for idx, im in enumerate(imgs):
            if idx > 0:
                sep_gen = torch.Generator("cpu").manual_seed(222222 + idx)
                parts.append(torch.randn((1, 2, self.hidden_dim), generator=sep_gen, dtype=torch.float32))
                mask_parts.append(torch.zeros((1, 2), dtype=torch.bool))
            iw, ih = im.size
            n_lat = (ih // self.vae_scale_factor) * (iw // self.vae_scale_factor)
            n_slots = max(1, n_lat // _IMG_TOKENS_PER_SLOT)
            parts.append(torch.zeros((1, n_slots, self.hidden_dim), dtype=torch.float32))
            mask_parts.append(torch.ones((1, n_slots), dtype=torch.bool))

        digest = hashlib.sha256((prompt or "").encode("utf-8")).digest()
        p_seed = int.from_bytes(digest[:8], "little")
        p_gen = torch.Generator("cpu").manual_seed(p_seed)
        parts.append(torch.randn((1, 4, self.hidden_dim), generator=p_gen, dtype=torch.float32))
        mask_parts.append(torch.zeros((1, 4), dtype=torch.bool))

        emb = torch.cat(parts, dim=1).to(device=dev)
        pad_mask = torch.cat(mask_parts, dim=1).to(device=dev)
        return emb, None, pad_mask

    @staticmethod
    def _pack_latents(
        latents: torch.Tensor, batch_size: int, num_channels_latents: int, height: int, width: int
    ) -> torch.Tensor:
        return latents.view(batch_size, num_channels_latents, height * width).transpose(1, 2)

    @staticmethod
    def _unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
        batch_size, _, channels = latents.shape
        lh = 2 * (int(height) // (vae_scale_factor * 2))
        lw = 2 * (int(width) // (vae_scale_factor * 2))
        return latents.transpose(1, 2).reshape(batch_size, channels, 1, lh, lw)

    def prepare_latents(
        self,
        images: Sequence[torch.Tensor] | None,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
        latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        lh = 2 * (int(height) // (self.vae_scale_factor * 2))
        lw = 2 * (int(width) // (self.vae_scale_factor * 2))

        image_latents = None
        if images is not None:
            all_img_latents = []
            for img_t in images:
                enc = self.vae.encode(img_t.to(device=device, dtype=self.vae.dtype)).latent_dist.mode()
                enc = enc.to(dtype=dtype)
                if batch_size > enc.shape[0]:
                    enc = torch.cat([enc] * (batch_size // enc.shape[0]), dim=0)
                ih_l, iw_l = int(enc.shape[3]), int(enc.shape[4])
                all_img_latents.append(self._pack_latents(enc, batch_size, num_channels_latents, ih_l, iw_l))
            image_latents = torch.cat(all_img_latents, dim=1)

        if latents is None:
            gen = generator if generator is not None else torch.Generator("cpu").manual_seed(0)
            noise = torch.randn((batch_size, 1, num_channels_latents, lh, lw), generator=gen, dtype=dtype)
            latents = self._pack_latents(noise.to(device=device), batch_size, num_channels_latents, lh, lw)
        else:
            latents = latents.to(device=device, dtype=dtype)
        return latents, image_latents


def make_tiny_qwen21_mock_pipeline(
    num_layers: int = 3,
    hidden_dim: int = 32,
    num_heads: int = 2,
    ref_tokens_per_img: int = 4,
    noisy_tokens: int = 4,
) -> _MockQwen21Pipeline:
    """Create a self-contained CPU PyTorch mock matching ``QwenImage21Pipeline``'s exact contract."""
    return _MockQwen21Pipeline(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        ref_tokens_per_img=ref_tokens_per_img,
        noisy_tokens=noisy_tokens,
    )


__all__ = [
    "Qwen21PrefixKVBank",
    "Qwen21Runtime",
    "QwenImage21KVCache",
    "QwenImage21KVLayerCache",
    "apply_rotary_emb_qwen",
    "check_qwen21_runtime_support",
    "load_qwen21_pipeline",
    "make_tiny_qwen21_mock_pipeline",
    "run_qwen21_prompt_change_pair",
    "run_qwen21_swap_prefix_probe",
]
