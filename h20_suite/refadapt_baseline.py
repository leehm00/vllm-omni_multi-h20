# SPDX-License-Identifier: Apache-2.0
"""RefAdapt-DiT (arXiv:2609.32415, Monotone Depth-Adaptive Reference Reuse) + RefAdapt-Within+Cross hybrid baseline."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image

from .fused_int8_rope import PreRopeInt8KV, _alloc_cpu_maybe_pinned, dequantize_grouped_int8
from .metrics import rgb_sha256
from .native_resolution import align_native_wh, resolve_native_canvas


@dataclass
class RefAdaptConfig:
    """Configuration for RefAdapt-DiT monotone depth-adaptive reuse and Within+Cross hybrid mode."""

    theta: float = 0.05
    warmup_steps: int = 4
    max_cache_age: int = 6
    head_agg: Literal["max", "mean"] = "max"
    attn_probe_q_chunk: int = 256
    enable_cross_hybrid: bool = False
    cross_switch_age: int = 2
    cross_safe_refs: tuple[int, ...] | None = None
    store_on_cpu: bool = False

    def __post_init__(self) -> None:
        if self.head_agg not in ("max", "mean"):
            raise ValueError(f"head_agg must be 'max' or 'mean', got {self.head_agg!r}")
        if int(self.attn_probe_q_chunk) < 1:
            raise ValueError(f"attn_probe_q_chunk must be >= 1, got {self.attn_probe_q_chunk}")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if int(self.max_cache_age) < 0:
            raise ValueError(f"max_cache_age must be >= 0, got {self.max_cache_age}")
        if int(self.cross_switch_age) < 0:
            raise ValueError(f"cross_switch_age must be >= 0, got {self.cross_switch_age}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": float(self.theta),
            "warmup_steps": int(self.warmup_steps),
            "max_cache_age": int(self.max_cache_age),
            "head_agg": str(self.head_agg),
            "attn_probe_q_chunk": int(self.attn_probe_q_chunk),
            "enable_cross_hybrid": bool(self.enable_cross_hybrid),
            "cross_switch_age": int(self.cross_switch_age),
            "cross_safe_refs": [int(r) for r in self.cross_safe_refs] if self.cross_safe_refs is not None else None,
            "store_on_cpu": bool(self.store_on_cpu),
        }


@dataclass
class RefAdaptStats:
    """Execution statistics and audit records for RefAdapt-DiT runs."""

    model_type: str
    config: RefAdaptConfig
    num_layers: int
    num_steps: int
    cfg_branches: int = 1
    total_calls: int = 0
    total_layer_calls: int = 0
    reused_layer_count: int = 0
    cross_reused_layer_count: int = 0
    n_adaptive_calls: int = 0
    n_full_calls: int = 0
    n_adaptive_steps: int = 0
    n_full_steps: int = 0
    n_refresh_steps: int = 0
    per_step_cutoffs: list[int] = field(default_factory=list)
    per_branch_cutoffs: dict[int, list[int]] = field(default_factory=dict)
    adaptive_cutoffs: list[int] = field(default_factory=list)
    per_call_records: list[dict[str, Any]] = field(default_factory=list)
    reused_by_step_layer: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    call_mac_records: list[dict[str, Any]] = field(default_factory=list)
    within_origins_read: set[int] = field(default_factory=set)
    cross_origins_read: set[int] = field(default_factory=set)
    monotonicity_violations: int = 0
    cross_age_violations: int = 0
    cross_hybrid_requested: bool = False
    cross_bank_entries: int = 0
    cross_hybrid_effective: bool = False
    mechanism_invalid_reason: str = "ok"
    probe_overhead_macs: int = 0
    captured_cross_bank: Any = None

    @property
    def mean_cutoff_depth(self) -> float:
        if not self.adaptive_cutoffs:
            return 0.0
        return float(sum(self.adaptive_cutoffs) / len(self.adaptive_cutoffs))

    @property
    def reused_layer_frac(self) -> float:
        if self.total_layer_calls <= 0:
            return 0.0
        return float(self.reused_layer_count / self.total_layer_calls)

    @property
    def cross_reused_layer_frac(self) -> float:
        if self.total_layer_calls <= 0:
            return 0.0
        return float(self.cross_reused_layer_count / self.total_layer_calls)

    def _refresh_mechanism_status(self) -> None:
        if self.cross_hybrid_requested:
            self.cross_hybrid_effective = bool(self.cross_reused_layer_count > 0)
        else:
            self.cross_hybrid_effective = False

        if self.total_calls <= 0 or self.total_layer_calls <= 0:
            self.mechanism_invalid_reason = "zero_calls"
        elif self.monotonicity_violations > 0:
            self.mechanism_invalid_reason = "monotonicity_violation"
        elif self.cross_age_violations > 0:
            self.mechanism_invalid_reason = "cross_age_violation"
        elif self.cross_hybrid_requested and self.cross_bank_entries == 0:
            self.mechanism_invalid_reason = "cross_hybrid_empty_bank"
        elif self.cross_hybrid_requested and self.reused_layer_count > 0 and self.cross_reused_layer_count == 0:
            self.mechanism_invalid_reason = "cross_hybrid_zero_cross_reads"
        else:
            self.mechanism_invalid_reason = "ok"

    @property
    def mechanism_valid(self) -> bool:
        if (
            self.total_calls <= 0
            or self.total_layer_calls <= 0
            or self.monotonicity_violations != 0
            or self.cross_age_violations != 0
        ):
            return False
        if self.cross_hybrid_requested:
            if self.cross_bank_entries == 0:
                return False
            if self.reused_layer_count > 0 and self.cross_reused_layer_count == 0:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        cap_count = 0
        if self.captured_cross_bank is not None:
            entries = getattr(self.captured_cross_bank, "entries", self.captured_cross_bank)
            if isinstance(entries, Mapping):
                cap_count = len(entries)
        return {
            "model_type": str(self.model_type),
            "config": self.config.to_dict(),
            "num_layers": int(self.num_layers),
            "num_steps": int(self.num_steps),
            "cfg_branches": int(self.cfg_branches),
            "mean_cutoff_depth": self.mean_cutoff_depth,
            "per_step_cutoffs": list(self.per_step_cutoffs),
            "per_branch_cutoffs": {int(k): list(v) for k, v in sorted(self.per_branch_cutoffs.items())},
            "adaptive_cutoffs": list(self.adaptive_cutoffs),
            "reused_layer_frac": self.reused_layer_frac,
            "cross_reused_layer_frac": self.cross_reused_layer_frac,
            "reused_layer_count": int(self.reused_layer_count),
            "cross_reused_layer_count": int(self.cross_reused_layer_count),
            "total_layer_calls": int(self.total_layer_calls),
            "total_calls": int(self.total_calls),
            "n_adaptive_steps": int(self.n_adaptive_steps),
            "n_full_steps": int(self.n_full_steps),
            "n_refresh_steps": int(self.n_refresh_steps),
            "n_adaptive_calls": int(self.n_adaptive_calls),
            "n_full_calls": int(self.n_full_calls),
            "cross_hybrid_requested": bool(self.cross_hybrid_requested),
            "cross_bank_entries": int(self.cross_bank_entries),
            "cross_hybrid_effective": bool(self.cross_hybrid_effective),
            "mechanism_valid": self.mechanism_valid,
            "mechanism_invalid_reason": str(self.mechanism_invalid_reason),
            "probe_overhead_macs": int(self.probe_overhead_macs),
            "monotonicity_violations": int(self.monotonicity_violations),
            "cross_age_violations": int(self.cross_age_violations),
            "within_origins_read": sorted(int(s) for s in self.within_origins_read),
            "cross_origins_read": sorted(int(s) for s in self.cross_origins_read),
            "captured_entries_count": int(cap_count),
            "per_call_records": list(self.per_call_records),
        }


@dataclass
class _BranchCacheState:
    h_ref: dict[int, torch.Tensor] = field(default_factory=dict)
    k_ref: dict[int, list[torch.Tensor]] = field(default_factory=dict)
    v_ref: dict[int, list[torch.Tensor]] = field(default_factory=dict)
    q_prev: dict[int, torch.Tensor] = field(default_factory=dict)
    m_prev: dict[int, torch.Tensor] = field(default_factory=dict)
    layer_cache_step: dict[int, int] = field(default_factory=dict)


def _offload_or_clone(tensor: torch.Tensor, *, store_on_cpu: bool) -> torch.Tensor:
    src = tensor.detach()
    if store_on_cpu:
        if not src.is_contiguous():
            src = src.contiguous()
        if src.device.type != "cuda":
            return src.clone()
        use_pin = bool(torch.cuda.is_available())
        dst, _ = _alloc_cpu_maybe_pinned(tuple(src.shape), dtype=src.dtype, pin_memory=use_pin)
        dst.copy_(src, non_blocking=False)
        return dst
    return src.clone()


def _restore_tensor(tensor: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if tensor.device == device and tensor.dtype == dtype:
        return tensor
    return tensor.to(device=device, dtype=dtype, non_blocking=False)


def _resolve_bank_entries(bank: Any) -> Mapping[Any, Any] | None:
    if bank is None:
        return None
    entries = getattr(bank, "entries", None)
    if isinstance(entries, Mapping):
        return entries
    if isinstance(bank, Mapping):
        return bank
    return None


def _unpack_cross_kv(
    entry: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(entry, PreRopeInt8KV):
        k_i8 = entry.k_int8.to(device=device, non_blocking=False)
        k_sc = entry.k_scale.to(device=device, non_blocking=False)
        v_i8 = entry.v_int8.to(device=device, non_blocking=False)
        v_sc = entry.v_scale.to(device=device, non_blocking=False)
        k_pre = dequantize_grouped_int8(k_i8, k_sc, out_dtype=dtype)
        v_raw = dequantize_grouped_int8(v_i8, v_sc, out_dtype=dtype)
        return k_pre, v_raw
    k_raw, v_raw = entry
    return (
        k_raw.to(device=device, dtype=dtype, non_blocking=False),
        v_raw.to(device=device, dtype=dtype, non_blocking=False),
    )


def _compute_chunked_target_to_ref_mass(
    q_target: torch.Tensor,
    k_all: torch.Tensor,
    ref_start: int,
    ref_end: int,
    *,
    q_chunk: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute lagged per-head target->ref attention mass [heads] using chunked softmax."""
    batch, n_tgt, heads, head_dim = q_target.shape
    if n_tgt <= 0 or ref_end <= ref_start:
        return torch.zeros((heads,), device=q_target.device, dtype=torch.float32)

    q_f = q_target.float().permute(0, 2, 1, 3)  # [B, H, N_tgt, D]
    k_t = k_all.float().permute(0, 2, 3, 1)  # [B, H, D, N_all]
    scale = 1.0 / math.sqrt(float(head_dim))
    chunk = max(1, int(q_chunk))

    mask_bias: torch.Tensor | None = None
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            if attention_mask.dtype == torch.bool:
                mask_bias = torch.where(attention_mask, 0.0, float("-inf")).to(device=q_target.device, dtype=torch.float32)
            else:
                mask_bias = attention_mask.to(device=q_target.device, dtype=torch.float32)
            mask_bias = mask_bias[:, None, None, :]
        elif attention_mask.ndim == 4:
            if attention_mask.dtype == torch.bool:
                mask_bias = torch.where(attention_mask, 0.0, float("-inf")).to(device=q_target.device, dtype=torch.float32)
            else:
                mask_bias = attention_mask.to(device=q_target.device, dtype=torch.float32)

    mass_sum = torch.zeros((heads,), device=q_target.device, dtype=torch.float32)
    for s0 in range(0, n_tgt, chunk):
        s1 = min(n_tgt, s0 + chunk)
        logits = torch.matmul(q_f[:, :, s0:s1, :], k_t) * scale
        if mask_bias is not None:
            if mask_bias.shape[-2] > 1:
                logits = logits + mask_bias[:, :, s0:s1, :]
            else:
                logits = logits + mask_bias
        probs = torch.softmax(logits, dim=-1)
        mass_sum = mass_sum + probs[..., ref_start:ref_end].sum(dim=(0, 2, 3))
    return (mass_sum / float(batch * n_tgt)).detach()


def _compute_refadapt_score(
    q_cur: torch.Tensor,
    q_prev: torch.Tensor,
    m_prev: torch.Tensor,
    *,
    head_agg: Literal["max", "mean"],
) -> float:
    """Compute scalar layer score from per-head relative query delta * lagged ref attention mass."""
    heads = int(q_cur.shape[2])
    qc = q_cur.float().permute(2, 0, 1, 3).reshape(heads, -1)
    qp = q_prev.to(device=q_cur.device, non_blocking=False).float().permute(2, 0, 1, 3).reshape(heads, -1)
    d_h = (qc - qp).norm(dim=-1) / (qp.norm(dim=-1) + 1e-6)
    prod = d_h * m_prev.to(device=q_cur.device, non_blocking=False).float()
    if head_agg == "mean":
        return float(prod.mean().item())
    return float(prod.max().item())


def _should_run_full_step(
    bstate: _BranchCacheState,
    step: int,
    num_layers: int,
    cfg: RefAdaptConfig,
) -> tuple[bool, bool]:
    """Return ``(is_full, is_periodic_refresh)`` for the current branch & step."""
    if step < int(cfg.warmup_steps):
        return True, False
    if len(bstate.layer_cache_step) < num_layers:
        return True, False
    oldest_step = min(bstate.layer_cache_step.values())
    age = int(step) - int(oldest_step)
    if int(cfg.max_cache_age) > 0 and age >= int(cfg.max_cache_age):
        return True, True
    return False, False


def _record_step_summary(
    stats: RefAdaptStats,
    *,
    step: int,
    branch: int,
    mode: str,
    is_refresh: bool,
    cutoff_depth: int,
    layer_reused_flags: list[bool],
    cross_reused_layers: int,
) -> None:
    # Verify strict monotonicity: once False (reactivated/full), never True (reused) again.
    seen_full = False
    for is_reused in layer_reused_flags:
        if not is_reused:
            seen_full = True
        elif seen_full:
            stats.monotonicity_violations += 1
            break

    n_reused = sum(1 for f in layer_reused_flags if f)
    stats.total_calls += 1
    stats.total_layer_calls += len(layer_reused_flags)
    stats.reused_layer_count += int(n_reused)
    stats.cross_reused_layer_count += int(cross_reused_layers)

    if mode == "adaptive":
        stats.n_adaptive_calls += 1
        stats.adaptive_cutoffs.append(int(cutoff_depth))
    else:
        stats.n_full_calls += 1

    stats.per_branch_cutoffs.setdefault(int(branch), []).append(int(cutoff_depth))
    if int(branch) == 0:
        stats.per_step_cutoffs.append(int(cutoff_depth))
        if mode == "adaptive":
            stats.n_adaptive_steps += 1
        else:
            stats.n_full_steps += 1
            if is_refresh:
                stats.n_refresh_steps += 1

    stats.per_call_records.append(
        {
            "step": int(step),
            "branch": int(branch),
            "mode": str(mode),
            "is_refresh": bool(is_refresh),
            "cutoff_depth": int(cutoff_depth),
            "reused_layers": int(n_reused),
            "cross_reused_layers": int(cross_reused_layers),
        }
    )
    stats._refresh_mechanism_status()


def _linear_macs(module: Any, rows: int) -> int:
    if module is None or int(rows) <= 0:
        return 0
    total = 0
    for mod in module.modules():
        if isinstance(mod, torch.nn.Linear):
            total += int(rows) * int(mod.in_features) * int(mod.out_features)
    return int(total)


def _record_cross_kv_read(
    stats: RefAdaptStats,
    *,
    matched_key: tuple[int, int, int],
    layer_age: int,
    cross_switch_age: int,
) -> None:
    """Record actual source step from matched cross-bank key and check age threshold."""
    src_idx = int(matched_key[0])
    src_step = src_idx // max(1, int(stats.cfg_branches))
    stats.cross_origins_read.add(src_step)
    if int(layer_age) <= int(cross_switch_age):
        stats.cross_age_violations += 1


def _load_ref_kv_for_reuse(
    *,
    rk: int,
    layer_idx: int,
    call: int,
    layer_age: int,
    bstate: _BranchCacheState,
    cfg: RefAdaptConfig,
    cross_entries: Mapping[Any, Any] | None,
    stats: RefAdaptStats,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Load pre-RoPE ref KV from cross bank (if eligible) or within-round cache and update audit."""
    cross_key = (int(call), int(layer_idx), int(rk))
    cross_allowed = (
        cfg.enable_cross_hybrid
        and layer_age > int(cfg.cross_switch_age)
        and (cfg.cross_safe_refs is None or rk in cfg.cross_safe_refs)
        and cross_entries is not None
        and cross_key in cross_entries
    )
    read_cross_key: tuple[int, int, int] | None = None
    if cross_allowed:
        k_pre, v_raw = _unpack_cross_kv(cross_entries[cross_key], device=device, dtype=dtype)
        read_cross_key = cross_key
    else:
        k_pre = _restore_tensor(bstate.k_ref[layer_idx][rk], device=device, dtype=dtype)
        v_raw = _restore_tensor(bstate.v_ref[layer_idx][rk], device=device, dtype=dtype)
        stats.within_origins_read.add(int(bstate.layer_cache_step[layer_idx]))

    if read_cross_key is not None:
        _record_cross_kv_read(
            stats,
            matched_key=read_cross_key,
            layer_age=layer_age,
            cross_switch_age=cfg.cross_switch_age,
        )
        return k_pre, v_raw, True
    return k_pre, v_raw, False


def _compute_text_seq_len_from_mask_compat(
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
) -> tuple[int, Any, torch.Tensor | None]:
    try:
        from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask

        return compute_text_seq_len_from_mask(encoder_hidden_states, encoder_hidden_states_mask)
    except Exception:
        return int(encoder_hidden_states.shape[1]), None, encoder_hidden_states_mask


def _parse_qwen_group_sizes(
    img_shapes: Any,
    *,
    total_img_tokens: int,
    batch_size: int,
    explicit_group_sizes: Sequence[int] | None,
) -> tuple[list[int], list[list[tuple[int, int, int]]] | None]:
    if img_shapes is not None and len(img_shapes) > 0:
        if isinstance(img_shapes[0], (list, tuple)) and len(img_shapes[0]) > 0 and isinstance(img_shapes[0][0], (list, tuple)):
            norm_shapes = [list(s) for s in img_shapes]
        else:
            norm_shapes = [list(img_shapes) for _ in range(batch_size)]
        sizes = [int(math.prod(s)) for s in norm_shapes[0]]
        if explicit_group_sizes is None and sum(sizes) == int(total_img_tokens):
            return sizes, norm_shapes
        if explicit_group_sizes is not None:
            exp_list = [int(x) for x in explicit_group_sizes]
            return exp_list, norm_shapes
        return sizes, norm_shapes
    if explicit_group_sizes is not None:
        return [int(x) for x in explicit_group_sizes], None
    return [int(total_img_tokens)], None


def _store_captured_kv(
    bank: Any,
    *,
    call: int,
    layer_idx: int,
    ref_k: int,
    k_pre: torch.Tensor,
    v_raw: torch.Tensor,
    store_on_cpu: bool,
) -> None:
    if bank is None:
        return
    if hasattr(bank, "put_from_device"):
        bank.put_from_device(int(call), int(layer_idx), int(ref_k), k_pre, v_raw, copy_stream=None)
        return
    if isinstance(bank, dict):
        bank[(int(call), int(layer_idx), int(ref_k))] = (
            _offload_or_clone(k_pre, store_on_cpu=store_on_cpu),
            _offload_or_clone(v_raw, store_on_cpu=store_on_cpu),
        )


def _qwen_run_full_block(
    block: Any,
    *,
    layer_idx: int,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    modulate_index: torch.Tensor | None,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    capture_bank: Any,
    stats: RefAdaptStats | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

    attn = block.attn
    heads = int(attn.heads)
    n_txt = int(encoder_hidden_states.shape[1])

    # Store H_ref[l] entering this block for future boundary reactivation
    if ref_slices:
        bstate.h_ref[layer_idx] = _offload_or_clone(hidden_states[:, n_noisy:], store_on_cpu=cfg.store_on_cpu)

    img_mod_params = block.img_mod(temb)
    txt_temb = torch.chunk(temb, 2, dim=0)[0] if bool(getattr(block, "zero_cond_t", False)) else temb
    txt_mod_params = block.txt_mod(txt_temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    img_modulated, img_gate1 = block._modulate(block.img_norm1(hidden_states), img_mod1, modulate_index)
    txt_modulated, txt_gate1 = block._modulate(block.txt_norm1(encoder_hidden_states), txt_mod1)

    img_q = attn.to_q(img_modulated).unflatten(-1, (heads, -1))
    img_k = attn.to_k(img_modulated).unflatten(-1, (heads, -1))
    img_v = attn.to_v(img_modulated).unflatten(-1, (heads, -1))

    txt_q = attn.add_q_proj(txt_modulated).unflatten(-1, (heads, -1))
    txt_k = attn.add_k_proj(txt_modulated).unflatten(-1, (heads, -1))
    txt_v = attn.add_v_proj(txt_modulated).unflatten(-1, (heads, -1))

    if attn.norm_q is not None:
        img_q = attn.norm_q(img_q)
    if attn.norm_k is not None:
        img_k = attn.norm_k(img_k)
    if attn.norm_added_q is not None:
        txt_q = attn.norm_added_q(txt_q)
    if attn.norm_added_k is not None:
        txt_k = attn.norm_added_k(txt_k)

    # Cache Pre-RoPE (K_ref, V_ref) per ref segment before applying RoPE
    if ref_slices:
        k_refs_l: list[torch.Tensor] = []
        v_refs_l: list[torch.Tensor] = []
        for rk, (rs, re) in enumerate(ref_slices):
            k_pre = img_k[:, rs:re]
            v_raw = img_v[:, rs:re]
            k_refs_l.append(_offload_or_clone(k_pre, store_on_cpu=cfg.store_on_cpu))
            v_refs_l.append(_offload_or_clone(v_raw, store_on_cpu=cfg.store_on_cpu))
            if capture_bank is not None:
                _store_captured_kv(
                    capture_bank,
                    call=call,
                    layer_idx=layer_idx,
                    ref_k=rk,
                    k_pre=k_pre,
                    v_raw=v_raw,
                    store_on_cpu=cfg.store_on_cpu,
                )
        bstate.k_ref[layer_idx] = k_refs_l
        bstate.v_ref[layer_idx] = v_refs_l

    if image_rotary_emb is not None:
        img_freqs, txt_freqs = image_rotary_emb
        img_q = apply_rotary_emb_qwen(img_q, img_freqs, use_real=False)
        img_k = apply_rotary_emb_qwen(img_k, img_freqs, use_real=False)
        txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
        txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)

    joint_q = torch.cat([txt_q, img_q], dim=1)
    joint_k = torch.cat([txt_k, img_k], dim=1)
    joint_v = torch.cat([txt_v, img_v], dim=1)

    q_target = img_q[:, :n_noisy]
    bstate.q_prev[layer_idx] = _offload_or_clone(q_target, store_on_cpu=cfg.store_on_cpu)
    if ref_slices:
        ref_start = n_txt + n_noisy
        ref_end = n_txt + int(img_k.shape[1])
        bstate.m_prev[layer_idx] = _compute_chunked_target_to_ref_mass(
            q_target,
            joint_k,
            ref_start,
            ref_end,
            q_chunk=cfg.attn_probe_q_chunk,
            attention_mask=attention_mask,
        )
        if stats is not None and int(q_target.shape[1]) > 0 and ref_end > ref_start:
            b_sz, n_tgt, h_cnt, d_head = q_target.shape
            stats.probe_overhead_macs += int(b_sz) * 2 * int(n_tgt) * int(joint_k.shape[1]) * int(h_cnt) * int(d_head)
    else:
        bstate.m_prev[layer_idx] = torch.zeros((heads,), device=img_q.device, dtype=torch.float32)
    bstate.layer_cache_step[layer_idx] = int(step)

    joint_hs = dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    joint_hs = joint_hs.flatten(2, 3).to(joint_q.dtype)
    txt_attn_out = attn.to_add_out(joint_hs[:, :n_txt, :].contiguous())
    img_attn_out = attn.to_out[0](joint_hs[:, n_txt:, :].contiguous())
    if len(attn.to_out) > 1:
        img_attn_out = attn.to_out[1](img_attn_out)

    hidden_states = hidden_states + img_gate1 * img_attn_out
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_out

    img_modulated2, img_gate2 = block._modulate(block.img_norm2(hidden_states), img_mod2, modulate_index)
    hidden_states = hidden_states + img_gate2 * block.img_mlp(img_modulated2)

    txt_modulated2, txt_gate2 = block._modulate(block.txt_norm2(encoder_hidden_states), txt_mod2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * block.txt_mlp(txt_modulated2)

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    if hidden_states.dtype == torch.float16:
        hidden_states = hidden_states.clip(-65504, 65504)

    return encoder_hidden_states, hidden_states


def _qwen_probe_and_maybe_reuse_block(
    block: Any,
    *,
    layer_idx: int,
    noisy_hs: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    noisy_modulate_index: torch.Tensor | None,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    cross_entries: Mapping[Any, Any] | None,
    stats: RefAdaptStats,
) -> tuple[bool, torch.Tensor, torch.Tensor, bool]:
    """Probe target query drift; reuse cached ref KV if score <= theta, else signal reactivation."""
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

    attn = block.attn
    heads = int(attn.heads)
    n_txt = int(encoder_hidden_states.shape[1])

    img_mod_params = block.img_mod(temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    noisy_modulated, noisy_gate1 = block._modulate(block.img_norm1(noisy_hs), img_mod1, noisy_modulate_index)

    q_target = attn.to_q(noisy_modulated).unflatten(-1, (heads, -1))
    if attn.norm_q is not None:
        q_target = attn.norm_q(q_target)

    img_freqs = image_rotary_emb[0] if image_rotary_emb is not None else None
    txt_freqs = image_rotary_emb[1] if image_rotary_emb is not None else None
    noisy_freqs = img_freqs[:n_noisy] if img_freqs is not None else None
    if noisy_freqs is not None:
        q_target = apply_rotary_emb_qwen(q_target, noisy_freqs, use_real=False)

    score = _compute_refadapt_score(
        q_target,
        bstate.q_prev[layer_idx],
        bstate.m_prev[layer_idx],
        head_agg=cfg.head_agg,
    )
    if score > float(cfg.theta):
        b_sz = int(noisy_hs.shape[0])
        stats.probe_overhead_macs += (
            _linear_macs(block.img_norm1, b_sz * int(n_noisy))
            + _linear_macs(block.img_mod, int(temb.shape[0]))
            + _linear_macs(attn.to_q, b_sz * int(n_noisy))
        )
        return False, encoder_hidden_states, noisy_hs, False

    # Reuse layer: compute K/V + MLP ONLY on [noisy] and [text]; splice cached/cross ref KV
    k_noisy = attn.to_k(noisy_modulated).unflatten(-1, (heads, -1))
    v_noisy = attn.to_v(noisy_modulated).unflatten(-1, (heads, -1))
    if attn.norm_k is not None:
        k_noisy = attn.norm_k(k_noisy)
    if noisy_freqs is not None:
        k_noisy = apply_rotary_emb_qwen(k_noisy, noisy_freqs, use_real=False)

    txt_temb = torch.chunk(temb, 2, dim=0)[0] if bool(getattr(block, "zero_cond_t", False)) else temb
    txt_mod_params = block.txt_mod(txt_temb)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)
    txt_modulated, txt_gate1 = block._modulate(block.txt_norm1(encoder_hidden_states), txt_mod1)

    txt_q = attn.add_q_proj(txt_modulated).unflatten(-1, (heads, -1))
    txt_k = attn.add_k_proj(txt_modulated).unflatten(-1, (heads, -1))
    txt_v = attn.add_v_proj(txt_modulated).unflatten(-1, (heads, -1))
    if attn.norm_added_q is not None:
        txt_q = attn.norm_added_q(txt_q)
    if attn.norm_added_k is not None:
        txt_k = attn.norm_added_k(txt_k)
    if txt_freqs is not None:
        txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
        txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)

    k_parts: list[torch.Tensor] = [txt_k, k_noisy]
    v_parts: list[torch.Tensor] = [txt_v, v_noisy]
    layer_age = int(step) - int(bstate.layer_cache_step[layer_idx])
    used_cross = False
    dev = noisy_hs.device
    dt = k_noisy.dtype

    for rk, (rs, re) in enumerate(ref_slices):
        k_pre, v_raw, read_cross = _load_ref_kv_for_reuse(
            rk=rk,
            layer_idx=layer_idx,
            call=call,
            layer_age=layer_age,
            bstate=bstate,
            cfg=cfg,
            cross_entries=cross_entries,
            stats=stats,
            device=dev,
            dtype=dt,
        )
        if read_cross:
            used_cross = True
        k_rot = apply_rotary_emb_qwen(k_pre, img_freqs[rs:re], use_real=False) if img_freqs is not None else k_pre
        k_parts.append(k_rot)
        v_parts.append(v_raw)

    joint_q = torch.cat([txt_q, q_target], dim=1)
    joint_k = torch.cat(k_parts, dim=1)
    joint_v = torch.cat(v_parts, dim=1)

    joint_hs = dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    joint_hs = joint_hs.flatten(2, 3).to(joint_q.dtype)
    txt_attn_out = attn.to_add_out(joint_hs[:, :n_txt, :].contiguous())
    noisy_attn_out = attn.to_out[0](joint_hs[:, n_txt:, :].contiguous())
    if len(attn.to_out) > 1:
        noisy_attn_out = attn.to_out[1](noisy_attn_out)

    noisy_hs = noisy_hs + noisy_gate1 * noisy_attn_out
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_out

    noisy_modulated2, noisy_gate2 = block._modulate(block.img_norm2(noisy_hs), img_mod2, noisy_modulate_index)
    noisy_hs = noisy_hs + noisy_gate2 * block.img_mlp(noisy_modulated2)

    txt_modulated2, txt_gate2 = block._modulate(block.txt_norm2(encoder_hidden_states), txt_mod2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * block.txt_mlp(txt_modulated2)

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    if noisy_hs.dtype == torch.float16:
        noisy_hs = noisy_hs.clip(-65504, 65504)

    return True, encoder_hidden_states, noisy_hs, used_cross


@contextlib.contextmanager
def install_qwen_refadapt(
    model: Any,
    *,
    cfg: RefAdaptConfig,
    num_steps: int,
    cfg_branches: int = 1,
    cross_ref_bank: Any = None,
    group_sizes: Sequence[int] | None = None,
    capture_cross_bank: bool = False,
):
    """Install RefAdapt-DiT monotone depth-adaptive controller onto a QwenImageTransformer2DModel."""
    orig_forward = model.forward
    orig_block_forwards = [blk.forward for blk in model.transformer_blocks]
    orig_attn_procs = [blk.attn.processor for blk in model.transformer_blocks]

    num_layers = len(model.transformer_blocks)
    eff_branches = max(1, int(cfg_branches))
    cross_entries = _resolve_bank_entries(cross_ref_bank)

    captured_bank: Any = None
    if capture_cross_bank:
        from .qwen_runtime import PreRopeQwenKVBank

        captured_bank = PreRopeQwenKVBank(
            payload_dtype="bf16",
            keep_on_device=(not cfg.store_on_cpu),
            pin_memory=False,
            n_layers=num_layers,
        )

    cross_bank_entries = (len(cross_entries) if cross_entries is not None else 0) if cfg.enable_cross_hybrid else 0
    stats = RefAdaptStats(
        model_type="qwen",
        config=cfg,
        num_layers=num_layers,
        num_steps=int(num_steps),
        cfg_branches=eff_branches,
        cross_hybrid_requested=bool(cfg.enable_cross_hybrid),
        cross_bank_entries=int(cross_bank_entries),
        captured_cross_bank=captured_bank,
    )
    branch_states: dict[int, _BranchCacheState] = {b: _BranchCacheState() for b in range(eff_branches)}
    runtime_meta: dict[str, Any] = {"call_counter": 0, "pending": None}

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        call = int(runtime_meta["call_counter"])
        runtime_meta["call_counter"] = call + 1
        step = call // eff_branches
        branch = call % eff_branches
        img_shapes = kwargs.get("img_shapes")
        if img_shapes is None and len(args) >= 5:
            img_shapes = args[4]
        runtime_meta["pending"] = {
            "call": call,
            "step": step,
            "branch": branch,
            "img_shapes": img_shapes,
        }

    hook_handle = model.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    def refadapt_forward(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_shapes: list[Any] | None = None,
        txt_seq_lens: list[int] | None = None,
        guidance: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        controlnet_block_samples: Any = None,
        additional_t_cond: Any = None,
        return_dict: bool = True,
    ):
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        del txt_seq_lens
        pending = runtime_meta.get("pending")
        runtime_meta["pending"] = None
        if pending is not None:
            call = int(pending["call"])
            step = int(pending["step"])
            branch = int(pending["branch"])
            eff_img_shapes = img_shapes if img_shapes is not None else pending["img_shapes"]
        else:
            call = int(runtime_meta["call_counter"])
            runtime_meta["call_counter"] = call + 1
            step = call // eff_branches
            branch = call % eff_branches
            eff_img_shapes = img_shapes

        bstate = branch_states.setdefault(branch, _BranchCacheState())
        batch_size = int(hidden_states.shape[0])
        total_img_tokens = int(hidden_states.shape[1])

        parsed_groups, norm_shapes = _parse_qwen_group_sizes(
            eff_img_shapes,
            total_img_tokens=total_img_tokens,
            batch_size=batch_size,
            explicit_group_sizes=group_sizes,
        )
        n_noisy = int(parsed_groups[0])
        ref_sizes = [int(x) for x in parsed_groups[1:]]
        ref_slices: list[tuple[int, int]] = []
        pos = n_noisy
        for sz in ref_sizes:
            ref_slices.append((pos, pos + sz))
            pos += sz

        if captured_bank is not None and captured_bank.group_sizes is None:
            captured_bank.group_sizes = list(parsed_groups)

        hs = model.img_in(hidden_states)
        ts = timestep.to(hs.dtype)
        zero_cond_t = bool(getattr(model, "zero_cond_t", False))
        if zero_cond_t:
            ts = torch.cat([ts, ts * 0], dim=0)
            if norm_shapes is not None:
                full_modulate_index = torch.tensor(
                    [
                        [0] * int(math.prod(sample[0])) + [1] * sum(int(math.prod(s)) for s in sample[1:])
                        for sample in norm_shapes
                    ],
                    device=ts.device,
                    dtype=torch.int,
                )
            else:
                full_modulate_index = torch.tensor(
                    [[0] * n_noisy + [1] * (total_img_tokens - n_noisy)] * batch_size,
                    device=ts.device,
                    dtype=torch.int,
                )
            noisy_modulate_index = full_modulate_index[:, :n_noisy]
        else:
            full_modulate_index = None
            noisy_modulate_index = None

        enc = model.txt_in(model.txt_norm(encoder_hidden_states))
        text_seq_len, _, enc_mask = _compute_text_seq_len_from_mask_compat(enc, encoder_hidden_states_mask)
        g_in = guidance.to(hs.dtype) * 1000 if guidance is not None else None
        temb = (
            model.time_text_embed(ts, hs, additional_t_cond)
            if g_in is None
            else model.time_text_embed(ts, g_in, hs, additional_t_cond)
        )

        rotary_shapes = norm_shapes if norm_shapes is not None else [[(1, 1, s) for s in parsed_groups]]
        image_rotary_emb = model.pos_embed(rotary_shapes, max_txt_seq_len=text_seq_len, device=hs.device)

        full_attn_mask = (attention_kwargs or {}).get("attention_mask", None)
        if enc_mask is not None:
            img_mask = torch.ones((batch_size, total_img_tokens), dtype=torch.bool, device=hs.device)
            full_attn_mask = torch.cat([enc_mask, img_mask], dim=1)

        is_full, is_refresh = _should_run_full_step(bstate, step, num_layers, cfg)
        has_refs = len(ref_slices) > 0
        if not has_refs:
            is_full = True

        layer_reused_flags: list[bool] = []
        cross_reused_layers = 0
        cutoff_depth = 0 if is_full else num_layers
        reactivated = False

        if is_full:
            for l_idx, blk in enumerate(model.transformer_blocks):
                enc, hs = _qwen_run_full_block(
                    blk,
                    layer_idx=l_idx,
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    attention_mask=full_attn_mask,
                    modulate_index=full_modulate_index,
                    n_noisy=n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                if controlnet_block_samples is not None:
                    interval = int(math.ceil(num_layers / len(controlnet_block_samples)))
                    hs = hs + controlnet_block_samples[l_idx // interval]
                layer_reused_flags.append(False)
        else:
            noisy_hs = hs[:, :n_noisy]
            for l_idx, blk in enumerate(model.transformer_blocks):
                if not reactivated:
                    reused, enc, noisy_hs, used_cross = _qwen_probe_and_maybe_reuse_block(
                        blk,
                        layer_idx=l_idx,
                        noisy_hs=noisy_hs,
                        encoder_hidden_states=enc,
                        temb=temb,
                        image_rotary_emb=image_rotary_emb,
                        attention_mask=full_attn_mask,
                        noisy_modulate_index=noisy_modulate_index,
                        n_noisy=n_noisy,
                        ref_slices=ref_slices,
                        bstate=bstate,
                        step=step,
                        call=call,
                        cfg=cfg,
                        cross_entries=cross_entries,
                        stats=stats,
                    )
                    if reused:
                        layer_reused_flags.append(True)
                        if used_cross:
                            cross_reused_layers += 1
                        if controlnet_block_samples is not None:
                            interval = int(math.ceil(num_layers / len(controlnet_block_samples)))
                            noisy_hs = noisy_hs + controlnet_block_samples[l_idx // interval][:, :n_noisy]
                        continue

                    # First reactivation layer l*: restore H_ref[l*] and concatenate [noisy_hs, H_ref[l*]]
                    reactivated = True
                    cutoff_depth = int(l_idx)
                    h_ref_l = _restore_tensor(bstate.h_ref[l_idx], device=noisy_hs.device, dtype=noisy_hs.dtype)
                    hs = torch.cat([noisy_hs, h_ref_l], dim=1)

                enc, hs = _qwen_run_full_block(
                    blk,
                    layer_idx=l_idx,
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    attention_mask=full_attn_mask,
                    modulate_index=full_modulate_index,
                    n_noisy=n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                if controlnet_block_samples is not None:
                    interval = int(math.ceil(num_layers / len(controlnet_block_samples)))
                    hs = hs + controlnet_block_samples[l_idx // interval]
                layer_reused_flags.append(False)

            if not reactivated:
                hs = noisy_hs

        _record_step_summary(
            stats,
            step=step,
            branch=branch,
            mode=("full" if is_full else "adaptive"),
            is_refresh=is_refresh,
            cutoff_depth=cutoff_depth,
            layer_reused_flags=layer_reused_flags,
            cross_reused_layers=cross_reused_layers,
        )
        stats.call_mac_records.append(
            {
                "call": int(call),
                "step": int(step),
                "branch": int(branch),
                "batch_size": int(batch_size),
                "n_text": int(enc.shape[1]),
                "group_sizes": list(parsed_groups),
                "reused_flags": list(layer_reused_flags),
            }
        )

        temb_out = temb.chunk(2, dim=0)[0] if zero_cond_t else temb
        if int(hs.shape[1]) == total_img_tokens:
            hs_out = model.norm_out(hs, temb_out)
            output = model.proj_out(hs_out)
        else:
            noisy_out = model.proj_out(model.norm_out(hs, temb_out))
            output = noisy_out.new_zeros((batch_size, total_img_tokens, int(noisy_out.shape[-1])))
            output[:, :n_noisy] = noisy_out

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    model.forward = refadapt_forward
    try:
        yield stats
    finally:
        stats._refresh_mechanism_status()
        hook_handle.remove()
        model.forward = orig_forward
        for blk, orig_bf, orig_ap in zip(model.transformer_blocks, orig_block_forwards, orig_attn_procs):
            blk.forward = orig_bf
            blk.attn.processor = orig_ap


def _parse_flux2_img_segments(
    img_ids: torch.Tensor | None,
    *,
    total_img_tokens: int,
    explicit_n_noisy: int | None,
    explicit_ref_sizes: Sequence[int] | None,
) -> tuple[int, list[int]]:
    if explicit_n_noisy is not None and explicit_ref_sizes is not None:
        return int(explicit_n_noisy), [int(x) for x in explicit_ref_sizes]

    if img_ids is not None:
        i_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
        t_coords = i_ids[:, 0].detach().cpu().tolist()
        if explicit_n_noisy is None:
            n_noisy = 0
            while n_noisy < len(t_coords) and int(t_coords[n_noisy]) == 0:
                n_noisy += 1
        else:
            n_noisy = int(explicit_n_noisy)
        if explicit_ref_sizes is not None:
            return n_noisy, [int(x) for x in explicit_ref_sizes]
        ref_sizes: list[int] = []
        idx = n_noisy
        while idx < len(t_coords):
            cur_t = t_coords[idx]
            end = idx + 1
            while end < len(t_coords) and t_coords[end] == cur_t:
                end += 1
            ref_sizes.append(end - idx)
            idx = end
        return n_noisy, ref_sizes

    if explicit_n_noisy is not None:
        n_noisy = int(explicit_n_noisy)
        rem = max(0, int(total_img_tokens) - n_noisy)
        return n_noisy, ([rem] if rem > 0 else [])
    return int(total_img_tokens), []


def _flux2_dual_run_full_block(
    block: Any,
    *,
    layer_idx: int,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb_mod_img: torch.Tensor,
    temb_mod_txt: torch.Tensor,
    img_rot: tuple[torch.Tensor, torch.Tensor],
    txt_rot: tuple[torch.Tensor, torch.Tensor],
    concat_rot: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    capture_bank: Any,
    stats: RefAdaptStats | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, _get_qkv_projections, apply_rotary_emb

    del img_rot, txt_rot
    attn = block.attn
    heads = int(attn.heads)
    n_txt = int(encoder_hidden_states.shape[1])

    if ref_slices:
        bstate.h_ref[layer_idx] = _offload_or_clone(hidden_states[:, n_noisy:], store_on_cpu=cfg.store_on_cpu)

    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(temb_mod_img, 2)
    (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
        temb_mod_txt, 2
    )

    norm_hs = (1 + scale_msa) * block.norm1(hidden_states) + shift_msa
    norm_enc = (1 + c_scale_msa) * block.norm1_context(encoder_hidden_states) + c_shift_msa

    q, k, v, enc_q, enc_k, enc_v = _get_qkv_projections(attn, norm_hs, norm_enc)
    q = attn.norm_q(q.unflatten(-1, (heads, -1)))
    k = attn.norm_k(k.unflatten(-1, (heads, -1)))
    v = v.unflatten(-1, (heads, -1))

    if ref_slices:
        k_refs_l: list[torch.Tensor] = []
        v_refs_l: list[torch.Tensor] = []
        for rk, (rs, re) in enumerate(ref_slices):
            k_pre = k[:, rs:re]
            v_raw = v[:, rs:re]
            k_refs_l.append(_offload_or_clone(k_pre, store_on_cpu=cfg.store_on_cpu))
            v_refs_l.append(_offload_or_clone(v_raw, store_on_cpu=cfg.store_on_cpu))
            if capture_bank is not None:
                _store_captured_kv(
                    capture_bank,
                    call=call,
                    layer_idx=layer_idx,
                    ref_k=rk,
                    k_pre=k_pre,
                    v_raw=v_raw,
                    store_on_cpu=cfg.store_on_cpu,
                )
        bstate.k_ref[layer_idx] = k_refs_l
        bstate.v_ref[layer_idx] = v_refs_l

    if attn.added_kv_proj_dim is not None:
        enc_q = attn.norm_added_q(enc_q.unflatten(-1, (heads, -1)))
        enc_k = attn.norm_added_k(enc_k.unflatten(-1, (heads, -1)))
        enc_v = enc_v.unflatten(-1, (heads, -1))
        joint_q = torch.cat([enc_q, q], dim=1)
        joint_k = torch.cat([enc_k, k], dim=1)
        joint_v = torch.cat([enc_v, v], dim=1)
    else:
        joint_q, joint_k, joint_v = q, k, v

    joint_q = apply_rotary_emb(joint_q, concat_rot, sequence_dim=1)
    joint_k = apply_rotary_emb(joint_k, concat_rot, sequence_dim=1)

    q_target = joint_q[:, n_txt : n_txt + n_noisy]
    bstate.q_prev[layer_idx] = _offload_or_clone(q_target, store_on_cpu=cfg.store_on_cpu)
    if ref_slices:
        ref_start = n_txt + n_noisy
        ref_end = int(joint_k.shape[1])
        bstate.m_prev[layer_idx] = _compute_chunked_target_to_ref_mass(
            q_target,
            joint_k,
            ref_start,
            ref_end,
            q_chunk=cfg.attn_probe_q_chunk,
            attention_mask=attention_mask,
        )
        if stats is not None and int(q_target.shape[1]) > 0 and ref_end > ref_start:
            b_sz, n_tgt, h_cnt, d_head = q_target.shape
            stats.probe_overhead_macs += int(b_sz) * 2 * int(n_tgt) * int(joint_k.shape[1]) * int(h_cnt) * int(d_head)
    else:
        bstate.m_prev[layer_idx] = torch.zeros((heads,), device=joint_q.device, dtype=torch.float32)
    bstate.layer_cache_step[layer_idx] = int(step)

    out = dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    out = out.flatten(2, 3).to(joint_q.dtype)
    enc_attn_out, hs_attn_out = out.split_with_sizes([n_txt, out.shape[1] - n_txt], dim=1)
    enc_attn_out = attn.to_add_out(enc_attn_out)
    hs_attn_out = attn.to_out[1](attn.to_out[0](hs_attn_out))

    hidden_states = hidden_states + gate_msa * hs_attn_out
    norm_hs2 = block.norm2(hidden_states) * (1 + scale_mlp) + shift_mlp
    hidden_states = hidden_states + gate_mlp * block.ff(norm_hs2)

    encoder_hidden_states = encoder_hidden_states + c_gate_msa * enc_attn_out
    norm_enc2 = block.norm2_context(encoder_hidden_states) * (1 + c_scale_mlp) + c_shift_mlp
    encoder_hidden_states = encoder_hidden_states + c_gate_mlp * block.ff_context(norm_enc2)
    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    return encoder_hidden_states, hidden_states


def _flux2_dual_probe_and_maybe_reuse_block(
    block: Any,
    *,
    layer_idx: int,
    noisy_hs: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb_mod_img: torch.Tensor,
    temb_mod_txt: torch.Tensor,
    img_rot: tuple[torch.Tensor, torch.Tensor],
    txt_rot: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    cross_entries: Mapping[Any, Any] | None,
    stats: RefAdaptStats,
) -> tuple[bool, torch.Tensor, torch.Tensor, bool]:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, apply_rotary_emb

    attn = block.attn
    heads = int(attn.heads)
    n_txt = int(encoder_hidden_states.shape[1])

    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(temb_mod_img, 2)
    norm_noisy = (1 + scale_msa) * block.norm1(noisy_hs) + shift_msa

    if bool(getattr(attn, "fused_projections", False)):
        inner_dim = int(attn.to_qkv.out_features) // 3
        w_q = attn.to_qkv.weight[:inner_dim]
        b_q = attn.to_qkv.bias[:inner_dim] if attn.to_qkv.bias is not None else None
        q_raw = F.linear(norm_noisy, w_q, b_q)
    else:
        q_raw = attn.to_q(norm_noisy)

    q_target = attn.norm_q(q_raw.unflatten(-1, (heads, -1)))
    noisy_rot = (img_rot[0][:n_noisy], img_rot[1][:n_noisy])
    q_target = apply_rotary_emb(q_target, noisy_rot, sequence_dim=1)

    score = _compute_refadapt_score(
        q_target,
        bstate.q_prev[layer_idx],
        bstate.m_prev[layer_idx],
        head_agg=cfg.head_agg,
    )
    if score > float(cfg.theta):
        b_sz = int(noisy_hs.shape[0])
        if bool(getattr(attn, "fused_projections", False)):
            inner_dim = int(attn.to_qkv.out_features) // 3
            q_proj_macs = b_sz * int(n_noisy) * int(attn.to_qkv.in_features) * inner_dim
        else:
            q_proj_macs = _linear_macs(attn.to_q, b_sz * int(n_noisy))
        stats.probe_overhead_macs += _linear_macs(block.norm1, b_sz * int(n_noisy)) + int(q_proj_macs)
        return False, encoder_hidden_states, noisy_hs, False

    if bool(getattr(attn, "fused_projections", False)):
        inner_dim = int(attn.to_qkv.out_features) // 3
        w_kv = attn.to_qkv.weight[inner_dim:]
        b_kv = attn.to_qkv.bias[inner_dim:] if attn.to_qkv.bias is not None else None
        k_raw, v_raw_n = F.linear(norm_noisy, w_kv, b_kv).chunk(2, dim=-1)
    else:
        k_raw = attn.to_k(norm_noisy)
        v_raw_n = attn.to_v(norm_noisy)

    k_noisy = apply_rotary_emb(attn.norm_k(k_raw.unflatten(-1, (heads, -1))), noisy_rot, sequence_dim=1)
    v_noisy = v_raw_n.unflatten(-1, (heads, -1))

    (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
        temb_mod_txt, 2
    )
    norm_enc = (1 + c_scale_msa) * block.norm1_context(encoder_hidden_states) + c_shift_msa
    if bool(getattr(attn, "fused_projections", False)):
        enc_q_raw, enc_k_raw, enc_v_raw = attn.to_added_qkv(norm_enc).chunk(3, dim=-1)
    else:
        enc_q_raw = attn.add_q_proj(norm_enc)
        enc_k_raw = attn.add_k_proj(norm_enc)
        enc_v_raw = attn.add_v_proj(norm_enc)

    enc_q = apply_rotary_emb(attn.norm_added_q(enc_q_raw.unflatten(-1, (heads, -1))), txt_rot, sequence_dim=1)
    enc_k = apply_rotary_emb(attn.norm_added_k(enc_k_raw.unflatten(-1, (heads, -1))), txt_rot, sequence_dim=1)
    enc_v = enc_v_raw.unflatten(-1, (heads, -1))

    k_parts: list[torch.Tensor] = [enc_k, k_noisy]
    v_parts: list[torch.Tensor] = [enc_v, v_noisy]
    layer_age = int(step) - int(bstate.layer_cache_step[layer_idx])
    used_cross = False
    dev = noisy_hs.device
    dt = k_noisy.dtype

    for rk, (rs, re) in enumerate(ref_slices):
        k_pre, v_ref_t, read_cross = _load_ref_kv_for_reuse(
            rk=rk,
            layer_idx=layer_idx,
            call=call,
            layer_age=layer_age,
            bstate=bstate,
            cfg=cfg,
            cross_entries=cross_entries,
            stats=stats,
            device=dev,
            dtype=dt,
        )
        if read_cross:
            used_cross = True
        ref_rot = (img_rot[0][rs:re], img_rot[1][rs:re])
        k_parts.append(apply_rotary_emb(k_pre, ref_rot, sequence_dim=1))
        v_parts.append(v_ref_t)

    joint_q = torch.cat([enc_q, q_target], dim=1)
    joint_k = torch.cat(k_parts, dim=1)
    joint_v = torch.cat(v_parts, dim=1)

    out = dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    out = out.flatten(2, 3).to(joint_q.dtype)
    enc_attn_out, noisy_attn_out = out.split_with_sizes([n_txt, out.shape[1] - n_txt], dim=1)
    enc_attn_out = attn.to_add_out(enc_attn_out)
    noisy_attn_out = attn.to_out[1](attn.to_out[0](noisy_attn_out))

    noisy_hs = noisy_hs + gate_msa * noisy_attn_out
    norm_noisy2 = block.norm2(noisy_hs) * (1 + scale_mlp) + shift_mlp
    noisy_hs = noisy_hs + gate_mlp * block.ff(norm_noisy2)

    encoder_hidden_states = encoder_hidden_states + c_gate_msa * enc_attn_out
    norm_enc2 = block.norm2_context(encoder_hidden_states) * (1 + c_scale_mlp) + c_shift_mlp
    encoder_hidden_states = encoder_hidden_states + c_gate_mlp * block.ff_context(norm_enc2)
    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

    return True, encoder_hidden_states, noisy_hs, used_cross


def _flux2_single_run_full_block(
    block: Any,
    *,
    layer_idx: int,
    joint_hs: torch.Tensor,
    temb_mod: torch.Tensor,
    concat_rot: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    n_txt: int,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    capture_bank: Any,
    stats: RefAdaptStats | None = None,
) -> torch.Tensor:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, apply_rotary_emb

    attn = block.attn
    heads = int(attn.heads)

    if ref_slices:
        bstate.h_ref[layer_idx] = _offload_or_clone(joint_hs[:, n_txt + n_noisy :], store_on_cpu=cfg.store_on_cpu)

    mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
    norm_hs = (1 + mod_scale) * block.norm(joint_hs) + mod_shift

    proj = attn.to_qkv_mlp_proj(norm_hs)
    qkv, mlp_hidden = torch.split(
        proj, [3 * int(attn.inner_dim), int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
    )
    q, k, v = qkv.chunk(3, dim=-1)
    q = attn.norm_q(q.unflatten(-1, (heads, -1)))
    k = attn.norm_k(k.unflatten(-1, (heads, -1)))
    v = v.unflatten(-1, (heads, -1))

    if ref_slices:
        k_refs_l: list[torch.Tensor] = []
        v_refs_l: list[torch.Tensor] = []
        for rk, (rs, re) in enumerate(ref_slices):
            k_pre = k[:, n_txt + rs : n_txt + re]
            v_raw = v[:, n_txt + rs : n_txt + re]
            k_refs_l.append(_offload_or_clone(k_pre, store_on_cpu=cfg.store_on_cpu))
            v_refs_l.append(_offload_or_clone(v_raw, store_on_cpu=cfg.store_on_cpu))
            if capture_bank is not None:
                _store_captured_kv(
                    capture_bank,
                    call=call,
                    layer_idx=layer_idx,
                    ref_k=rk,
                    k_pre=k_pre,
                    v_raw=v_raw,
                    store_on_cpu=cfg.store_on_cpu,
                )
        bstate.k_ref[layer_idx] = k_refs_l
        bstate.v_ref[layer_idx] = v_refs_l

    q = apply_rotary_emb(q, concat_rot, sequence_dim=1)
    k = apply_rotary_emb(k, concat_rot, sequence_dim=1)

    q_target = q[:, n_txt : n_txt + n_noisy]
    bstate.q_prev[layer_idx] = _offload_or_clone(q_target, store_on_cpu=cfg.store_on_cpu)
    if ref_slices:
        ref_start = n_txt + n_noisy
        ref_end = int(k.shape[1])
        bstate.m_prev[layer_idx] = _compute_chunked_target_to_ref_mass(
            q_target,
            k,
            ref_start,
            ref_end,
            q_chunk=cfg.attn_probe_q_chunk,
            attention_mask=attention_mask,
        )
        if stats is not None and int(q_target.shape[1]) > 0 and ref_end > ref_start:
            b_sz, n_tgt, h_cnt, d_head = q_target.shape
            stats.probe_overhead_macs += int(b_sz) * 2 * int(n_tgt) * int(k.shape[1]) * int(h_cnt) * int(d_head)
    else:
        bstate.m_prev[layer_idx] = torch.zeros((heads,), device=q.device, dtype=torch.float32)
    bstate.layer_cache_step[layer_idx] = int(step)

    attn_out = dispatch_attention_fn(
        q,
        k,
        v,
        attn_mask=attention_mask,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    attn_out = attn_out.flatten(2, 3).to(q.dtype)
    mlp_act = attn.mlp_act_fn(mlp_hidden)
    out = attn.to_out(torch.cat([attn_out, mlp_act], dim=-1))
    joint_hs = joint_hs + mod_gate * out
    if joint_hs.dtype == torch.float16:
        joint_hs = joint_hs.clip(-65504, 65504)
    return joint_hs


def _flux2_single_probe_and_maybe_reuse_block(
    block: Any,
    *,
    layer_idx: int,
    joint_active_hs: torch.Tensor,
    temb_mod: torch.Tensor,
    img_rot: tuple[torch.Tensor, torch.Tensor],
    txt_rot: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    n_txt: int,
    n_noisy: int,
    ref_slices: list[tuple[int, int]],
    bstate: _BranchCacheState,
    step: int,
    call: int,
    cfg: RefAdaptConfig,
    cross_entries: Mapping[Any, Any] | None,
    stats: RefAdaptStats,
) -> tuple[bool, torch.Tensor, bool]:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, apply_rotary_emb

    attn = block.attn
    heads = int(attn.heads)
    inner_dim = int(attn.inner_dim)

    mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
    norm_active = (1 + mod_scale) * block.norm(joint_active_hs) + mod_shift

    w_proj = attn.to_qkv_mlp_proj.weight
    b_proj = attn.to_qkv_mlp_proj.bias
    q_noisy_raw = F.linear(
        norm_active[:, n_txt:],
        w_proj[:inner_dim],
        b_proj[:inner_dim] if b_proj is not None else None,
    )
    q_target = attn.norm_q(q_noisy_raw.unflatten(-1, (heads, -1)))
    noisy_rot = (img_rot[0][:n_noisy], img_rot[1][:n_noisy])
    q_target = apply_rotary_emb(q_target, noisy_rot, sequence_dim=1)

    score = _compute_refadapt_score(
        q_target,
        bstate.q_prev[layer_idx],
        bstate.m_prev[layer_idx],
        head_agg=cfg.head_agg,
    )
    if score > float(cfg.theta):
        b_sz = int(joint_active_hs.shape[0])
        stats.probe_overhead_macs += _linear_macs(block.norm, b_sz * int(n_noisy)) + (
            b_sz * int(n_noisy) * int(w_proj.shape[1]) * inner_dim
        )
        return False, joint_active_hs, False

    # Reuse layer: finish [text, noisy] K/V/MLP only, skip ALL refs
    txt_proj = attn.to_qkv_mlp_proj(norm_active[:, :n_txt])
    txt_qkv, txt_mlp = torch.split(
        txt_proj, [3 * inner_dim, int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
    )
    txt_q_raw, txt_k_raw, txt_v_raw = txt_qkv.chunk(3, dim=-1)

    rem_noisy = F.linear(
        norm_active[:, n_txt:],
        w_proj[inner_dim:],
        b_proj[inner_dim:] if b_proj is not None else None,
    )
    k_noisy_raw, v_noisy_raw, noisy_mlp = torch.split(
        rem_noisy, [inner_dim, inner_dim, int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
    )

    txt_q = apply_rotary_emb(attn.norm_q(txt_q_raw.unflatten(-1, (heads, -1))), txt_rot, sequence_dim=1)
    txt_k = apply_rotary_emb(attn.norm_k(txt_k_raw.unflatten(-1, (heads, -1))), txt_rot, sequence_dim=1)
    txt_v = txt_v_raw.unflatten(-1, (heads, -1))

    k_noisy = apply_rotary_emb(attn.norm_k(k_noisy_raw.unflatten(-1, (heads, -1))), noisy_rot, sequence_dim=1)
    v_noisy = v_noisy_raw.unflatten(-1, (heads, -1))

    k_parts: list[torch.Tensor] = [txt_k, k_noisy]
    v_parts: list[torch.Tensor] = [txt_v, v_noisy]
    layer_age = int(step) - int(bstate.layer_cache_step[layer_idx])
    used_cross = False
    dev = joint_active_hs.device
    dt = k_noisy.dtype

    for rk, (rs, re) in enumerate(ref_slices):
        k_pre, v_ref_t, read_cross = _load_ref_kv_for_reuse(
            rk=rk,
            layer_idx=layer_idx,
            call=call,
            layer_age=layer_age,
            bstate=bstate,
            cfg=cfg,
            cross_entries=cross_entries,
            stats=stats,
            device=dev,
            dtype=dt,
        )
        if read_cross:
            used_cross = True
        ref_rot = (img_rot[0][rs:re], img_rot[1][rs:re])
        k_parts.append(apply_rotary_emb(k_pre, ref_rot, sequence_dim=1))
        v_parts.append(v_ref_t)

    joint_q = torch.cat([txt_q, q_target], dim=1)
    joint_k = torch.cat(k_parts, dim=1)
    joint_v = torch.cat(v_parts, dim=1)

    attn_out = dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    attn_out = attn_out.flatten(2, 3).to(joint_q.dtype)
    mlp_hidden = torch.cat([txt_mlp, noisy_mlp], dim=1)
    mlp_act = attn.mlp_act_fn(mlp_hidden)
    out = attn.to_out(torch.cat([attn_out, mlp_act], dim=-1))

    joint_active_hs = joint_active_hs + mod_gate * out
    if joint_active_hs.dtype == torch.float16:
        joint_active_hs = joint_active_hs.clip(-65504, 65504)
    return True, joint_active_hs, used_cross


@contextlib.contextmanager
def install_flux2_refadapt(
    model: Any,
    *,
    cfg: RefAdaptConfig,
    num_steps: int,
    cross_ref_bank: Any = None,
    n_noisy: int | None = None,
    ref_sizes: Sequence[int] | None = None,
    capture_cross_bank: bool = False,
):
    """Install RefAdapt-DiT monotone depth-adaptive controller sequentially over FLUX.2 dual + single blocks."""
    orig_forward = model.forward
    orig_dual_forwards = [blk.forward for blk in model.transformer_blocks]
    orig_dual_procs = [blk.attn.processor for blk in model.transformer_blocks]
    orig_single_forwards = [blk.forward for blk in model.single_transformer_blocks]
    orig_single_procs = [blk.attn.processor for blk in model.single_transformer_blocks]

    num_dual = len(model.transformer_blocks)
    num_single = len(model.single_transformer_blocks)
    num_layers = num_dual + num_single
    cross_entries = _resolve_bank_entries(cross_ref_bank)

    captured_bank: Any = None
    if capture_cross_bank:
        from .flux2_runtime import Flux2PreRopeStepBank

        captured_bank = Flux2PreRopeStepBank(
            payload_dtype="bf16",
            keep_on_device=(not cfg.store_on_cpu),
            pin_memory=False,
        )

    cross_bank_entries = (len(cross_entries) if cross_entries is not None else 0) if cfg.enable_cross_hybrid else 0
    stats = RefAdaptStats(
        model_type="flux2",
        config=cfg,
        num_layers=num_layers,
        num_steps=int(num_steps),
        cfg_branches=1,
        cross_hybrid_requested=bool(cfg.enable_cross_hybrid),
        cross_bank_entries=int(cross_bank_entries),
        captured_cross_bank=captured_bank,
    )
    bstate = _BranchCacheState()
    runtime_meta: dict[str, Any] = {"call_counter": 0, "pending": None}

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        call = int(runtime_meta["call_counter"])
        runtime_meta["call_counter"] = call + 1
        img_ids = kwargs.get("img_ids")
        if img_ids is None and len(args) >= 4:
            img_ids = args[3]
        txt_ids = kwargs.get("txt_ids")
        if txt_ids is None and len(args) >= 5:
            txt_ids = args[4]
        runtime_meta["pending"] = {
            "call": call,
            "step": call,
            "img_ids": img_ids,
            "txt_ids": txt_ids,
        }

    hook_handle = model.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    def refadapt_forward(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ):
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        pending = runtime_meta.get("pending")
        runtime_meta["pending"] = None
        if pending is not None:
            call = int(pending["call"])
            step = int(pending["step"])
            eff_img_ids = img_ids if img_ids is not None else pending["img_ids"]
            eff_txt_ids = txt_ids if txt_ids is not None else pending["txt_ids"]
        else:
            call = int(runtime_meta["call_counter"])
            runtime_meta["call_counter"] = call + 1
            step = call
            eff_img_ids = img_ids
            eff_txt_ids = txt_ids

        batch_size = int(hidden_states.shape[0])
        total_img_tokens = int(hidden_states.shape[1])
        n_txt = int(encoder_hidden_states.shape[1])
        eff_n_noisy, eff_ref_sizes = _parse_flux2_img_segments(
            eff_img_ids,
            total_img_tokens=total_img_tokens,
            explicit_n_noisy=n_noisy,
            explicit_ref_sizes=ref_sizes,
        )
        ref_slices: list[tuple[int, int]] = []
        pos = eff_n_noisy
        for sz in eff_ref_sizes:
            ref_slices.append((pos, pos + sz))
            pos += sz

        if captured_bank is not None and not captured_bank.ref_tokens_by_k:
            captured_bank.ref_tokens_by_k = {rk: int(sz) for rk, sz in enumerate(eff_ref_sizes)}

        ts = timestep.to(hidden_states.dtype) * 1000
        g_in = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
        temb = model.time_guidance_embed(ts, g_in)

        double_mod_img = model.double_stream_modulation_img(temb)
        double_mod_txt = model.double_stream_modulation_txt(temb)
        single_mod = model.single_stream_modulation(temb)

        hs = model.x_embedder(hidden_states)
        enc = model.context_embedder(encoder_hidden_states)

        i_ids = eff_img_ids[0] if (eff_img_ids is not None and eff_img_ids.ndim == 3) else eff_img_ids
        t_ids = eff_txt_ids[0] if (eff_txt_ids is not None and eff_txt_ids.ndim == 3) else eff_txt_ids
        img_rot = model.pos_embed(i_ids)
        txt_rot = model.pos_embed(t_ids)
        concat_rot = (
            torch.cat([txt_rot[0], img_rot[0]], dim=0),
            torch.cat([txt_rot[1], img_rot[1]], dim=0),
        )
        attention_mask = (joint_attention_kwargs or {}).get("attention_mask", None)

        is_full, is_refresh = _should_run_full_step(bstate, step, num_layers, cfg)
        has_refs = len(ref_slices) > 0
        if not has_refs:
            is_full = True

        layer_reused_flags: list[bool] = []
        cross_reused_layers = 0
        cutoff_depth = 0 if is_full else num_layers
        reactivated = False
        all_ref_indices = list(range(len(eff_ref_sizes)))

        if is_full:
            for l_idx, blk in enumerate(model.transformer_blocks):
                enc, hs = _flux2_dual_run_full_block(
                    blk,
                    layer_idx=l_idx,
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    img_rot=img_rot,
                    txt_rot=txt_rot,
                    concat_rot=concat_rot,
                    attention_mask=attention_mask,
                    n_noisy=eff_n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                layer_reused_flags.append(False)
                stats.reused_by_step_layer[(step, l_idx)] = []

            joint_hs = torch.cat([enc, hs], dim=1)
            for s_idx, sblk in enumerate(model.single_transformer_blocks):
                l_idx = num_dual + s_idx
                joint_hs = _flux2_single_run_full_block(
                    sblk,
                    layer_idx=l_idx,
                    joint_hs=joint_hs,
                    temb_mod=single_mod,
                    concat_rot=concat_rot,
                    attention_mask=attention_mask,
                    n_txt=n_txt,
                    n_noisy=eff_n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                layer_reused_flags.append(False)
                stats.reused_by_step_layer[(step, l_idx)] = []
            hs_final = joint_hs[:, n_txt:, ...]
        else:
            noisy_hs = hs[:, :eff_n_noisy]
            for l_idx, blk in enumerate(model.transformer_blocks):
                if not reactivated:
                    reused, enc, noisy_hs, used_cross = _flux2_dual_probe_and_maybe_reuse_block(
                        blk,
                        layer_idx=l_idx,
                        noisy_hs=noisy_hs,
                        encoder_hidden_states=enc,
                        temb_mod_img=double_mod_img,
                        temb_mod_txt=double_mod_txt,
                        img_rot=img_rot,
                        txt_rot=txt_rot,
                        attention_mask=attention_mask,
                        n_noisy=eff_n_noisy,
                        ref_slices=ref_slices,
                        bstate=bstate,
                        step=step,
                        call=call,
                        cfg=cfg,
                        cross_entries=cross_entries,
                        stats=stats,
                    )
                    if reused:
                        layer_reused_flags.append(True)
                        stats.reused_by_step_layer[(step, l_idx)] = list(all_ref_indices)
                        if used_cross:
                            cross_reused_layers += 1
                        continue

                    reactivated = True
                    cutoff_depth = int(l_idx)
                    h_ref_l = _restore_tensor(bstate.h_ref[l_idx], device=noisy_hs.device, dtype=noisy_hs.dtype)
                    hs = torch.cat([noisy_hs, h_ref_l], dim=1)

                enc, hs = _flux2_dual_run_full_block(
                    blk,
                    layer_idx=l_idx,
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    img_rot=img_rot,
                    txt_rot=txt_rot,
                    concat_rot=concat_rot,
                    attention_mask=attention_mask,
                    n_noisy=eff_n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                layer_reused_flags.append(False)
                stats.reused_by_step_layer[(step, l_idx)] = []

            if reactivated:
                joint_hs = torch.cat([enc, hs], dim=1)
            else:
                joint_active_hs = torch.cat([enc, noisy_hs], dim=1)
                joint_hs = joint_active_hs

            for s_idx, sblk in enumerate(model.single_transformer_blocks):
                l_idx = num_dual + s_idx
                if not reactivated:
                    reused, joint_active_hs, used_cross = _flux2_single_probe_and_maybe_reuse_block(
                        sblk,
                        layer_idx=l_idx,
                        joint_active_hs=joint_active_hs,
                        temb_mod=single_mod,
                        img_rot=img_rot,
                        txt_rot=txt_rot,
                        attention_mask=attention_mask,
                        n_txt=n_txt,
                        n_noisy=eff_n_noisy,
                        ref_slices=ref_slices,
                        bstate=bstate,
                        step=step,
                        call=call,
                        cfg=cfg,
                        cross_entries=cross_entries,
                        stats=stats,
                    )
                    if reused:
                        layer_reused_flags.append(True)
                        stats.reused_by_step_layer[(step, l_idx)] = list(all_ref_indices)
                        if used_cross:
                            cross_reused_layers += 1
                        continue

                    reactivated = True
                    cutoff_depth = int(l_idx)
                    h_ref_l = _restore_tensor(
                        bstate.h_ref[l_idx], device=joint_active_hs.device, dtype=joint_active_hs.dtype
                    )
                    joint_hs = torch.cat([joint_active_hs, h_ref_l], dim=1)

                joint_hs = _flux2_single_run_full_block(
                    sblk,
                    layer_idx=l_idx,
                    joint_hs=joint_hs,
                    temb_mod=single_mod,
                    concat_rot=concat_rot,
                    attention_mask=attention_mask,
                    n_txt=n_txt,
                    n_noisy=eff_n_noisy,
                    ref_slices=ref_slices,
                    bstate=bstate,
                    step=step,
                    call=call,
                    cfg=cfg,
                    capture_bank=captured_bank,
                    stats=stats,
                )
                layer_reused_flags.append(False)
                stats.reused_by_step_layer[(step, l_idx)] = []

            if reactivated:
                hs_final = joint_hs[:, n_txt:, ...]
            else:
                hs_final = joint_active_hs[:, n_txt:, ...]

        _record_step_summary(
            stats,
            step=step,
            branch=0,
            mode=("full" if is_full else "adaptive"),
            is_refresh=is_refresh,
            cutoff_depth=cutoff_depth,
            layer_reused_flags=layer_reused_flags,
            cross_reused_layers=cross_reused_layers,
        )
        stats.call_mac_records.append(
            {
                "call": int(call),
                "step": int(step),
                "n_txt": int(n_txt),
                "n_noisy": int(eff_n_noisy),
                "ref_sizes": list(eff_ref_sizes),
                "reused_flags": list(layer_reused_flags),
            }
        )

        if int(hs_final.shape[1]) == total_img_tokens:
            hs_out = model.norm_out(hs_final, temb)
            output = model.proj_out(hs_out)
        else:
            noisy_out = model.proj_out(model.norm_out(hs_final, temb))
            output = noisy_out.new_zeros((batch_size, total_img_tokens, int(noisy_out.shape[-1])))
            output[:, :eff_n_noisy] = noisy_out

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    model.forward = refadapt_forward
    try:
        yield stats
    finally:
        stats._refresh_mechanism_status()
        hook_handle.remove()
        model.forward = orig_forward
        for blk, orig_bf, orig_ap in zip(model.transformer_blocks, orig_dual_forwards, orig_dual_procs):
            blk.forward = orig_bf
            blk.attn.processor = orig_ap
        for sblk, orig_sf, orig_sp in zip(model.single_transformer_blocks, orig_single_forwards, orig_single_procs):
            sblk.forward = orig_sf
            sblk.attn.processor = orig_sp


def _validate_resolution_mode(resolution_mode: str) -> Literal["native", "512", "1024"]:
    mode = str(resolution_mode).strip().lower()
    if mode not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")
    return mode  # type: ignore[return-value]


def _compute_qwen_refadapt_macs(model: Any, stats: RefAdaptStats) -> tuple[int, int]:
    from .qwen_runtime import per_ref_qwen_call_macs

    mac_cache: dict[tuple[int, int, tuple[int, ...], tuple[int, ...]], dict[str, int]] = {}
    native_total = 0
    method_total = 0
    for rec in stats.call_mac_records:
        batch = int(rec["batch_size"])
        n_txt = int(rec["n_text"])
        groups = [int(x) for x in rec["group_sizes"]]
        all_refs = tuple(range(max(0, len(groups) - 1)))
        key_nat = (batch, n_txt, tuple(groups), all_refs)
        if key_nat not in mac_cache:
            mac_cache[key_nat] = per_ref_qwen_call_macs(model, groups, all_refs, n_txt, batch=batch)
        nat_info = mac_cache[key_nat]
        native_total += int(nat_info["total"])

        reused_flags = rec["reused_flags"]
        if not any(reused_flags):
            method_total += int(nat_info["total"])
        else:
            key_reuse = (batch, n_txt, tuple(groups), ())
            if key_reuse not in mac_cache:
                mac_cache[key_reuse] = per_ref_qwen_call_macs(
                    model, groups, (), n_txt, batch=batch, active_kv_refs=all_refs
                )
            reuse_info = mac_cache[key_reuse]
            call_macs = int(nat_info["root_linear"])
            for is_reused in reused_flags:
                call_macs += int(reuse_info["per_block_total"] if is_reused else nat_info["per_block_total"])
            method_total += call_macs
    method_total += int(stats.probe_overhead_macs)
    return int(native_total), int(method_total)


def _build_refadapt_action_audit(stats: RefAdaptStats) -> dict[str, Any]:
    n_within_steps = 0
    n_cross_steps = 0
    n_within_calls = 0
    n_cross_calls = 0
    for rec in stats.per_call_records:
        if rec["mode"] != "adaptive":
            continue
        has_cross = int(rec["cross_reused_layers"]) > 0
        has_within = int(rec["reused_layers"]) > int(rec["cross_reused_layers"])
        if has_cross:
            n_cross_calls += 1
        if has_within:
            n_within_calls += 1
        if int(rec["branch"]) == 0:
            if has_cross:
                n_cross_steps += 1
            if has_within:
                n_within_steps += 1
    return {
        "n_fresh_steps": int(stats.n_full_steps),
        "n_within_steps": int(n_within_steps),
        "n_cross_steps": int(n_cross_steps),
        "n_refresh_steps": int(stats.n_refresh_steps),
        "n_fresh_calls": int(stats.n_full_calls),
        "n_within_calls": int(n_within_calls),
        "n_cross_calls": int(n_cross_calls),
        "reused_layer_count": int(stats.reused_layer_count),
        "cross_reused_layer_count": int(stats.cross_reused_layer_count),
        "actual_within_origins_read": sorted(int(s) for s in stats.within_origins_read),
        "actual_cross_origins_read": sorted(int(s) for s in stats.cross_origins_read),
        "n_noisy_skipped_sites": 0,
        "n_noisy_skipped_blocks": 0,
        "n_late_cfg_skipped_steps": 0,
    }


@torch.no_grad()
def run_qwen_refadapt(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    seed: int = 0,
    cfg_spec: RefAdaptConfig,
    resolution_mode: Literal["native", "512", "1024"] = "native",
    negative_prompt: str = "",
    cross_ref_bank: Any = None,
    capture_cross_bank: bool = False,
    steps: int | None = None,
) -> tuple[Image.Image, Any, dict[str, Any]]:
    """Run RefAdapt-DiT (or RefAdapt-Within+Cross) on Qwen-Image-Edit-2509."""
    from .qwen_runtime import TOTAL_STEPS, build_qwen_schedule

    mode = _validate_resolution_mode(resolution_mode)
    if not images:
        raise ValueError("run_qwen_refadapt requires at least one reference image")

    eff_steps = int(steps) if steps is not None else int(TOTAL_STEPS)
    do_true_cfg = float(rt.cfg) > 1.0 and negative_prompt is not None
    eff_branches = 2 if do_true_cfg else 1
    sched = build_qwen_schedule("RefAdapt", len(images), steps=eff_steps, branches=eff_branches)

    if mode == "native":
        nat_w, nat_h = resolve_native_canvas(images, multiple_of=32, max_area=None)
        target_h: int | None = int(nat_h)
        target_w: int | None = int(nat_w)
        preserve_native = True
    else:
        res = int(mode)
        target_h = res
        target_w = res
        preserve_native = False

    with install_qwen_refadapt(
        rt.model,
        cfg=cfg_spec,
        num_steps=eff_steps,
        cfg_branches=eff_branches,
        cross_ref_bank=cross_ref_bank,
        capture_cross_bank=capture_cross_bank,
    ) as ra_stats:
        out_image, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            seed=int(seed),
            negative_prompt=negative_prompt,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
            height=target_h,
            width=target_w,
            preserve_native_ref_res=preserve_native,
        )

    mac_nat, mac_meth = _compute_qwen_refadapt_macs(rt.model, ra_stats)
    mac_speedup = float(mac_nat) / float(mac_meth) if mac_meth > 0 else 1.0
    stats["arm"] = "RefAdapt-Within+Cross" if cfg_spec.enable_cross_hybrid else "RefAdapt-Within"
    stats["theoretical_native_macs"] = int(mac_nat)
    stats["theoretical_method_macs"] = int(mac_meth)
    stats["theoretical_macs_speedup"] = float(mac_speedup)
    stats["mechanism_valid"] = bool(ra_stats.mechanism_valid)
    stats["mechanism_invalid_reason"] = str(ra_stats.mechanism_invalid_reason)
    stats["probe_overhead_macs"] = int(ra_stats.probe_overhead_macs)
    stats["refadapt_stats"] = ra_stats.to_dict()
    stats["action_audit"] = _build_refadapt_action_audit(ra_stats)
    if "geometry" in stats and isinstance(stats["geometry"], dict):
        stats["geometry"]["resolution_mode"] = mode
    else:
        stats["geometry"] = {"resolution_mode": mode}

    if out_image is None:
        raise RuntimeError("run_qwen_refadapt produced no output image")
    return out_image, ra_stats.captured_cross_bank, stats


@torch.no_grad()
def run_flux2_refadapt(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    seed: int = 0,
    cfg_spec: RefAdaptConfig,
    num_inference_steps: int = 4,
    resolution_mode: Literal["native", "512", "1024"] = "native",
    cross_ref_bank: Any = None,
    capture_cross_bank: bool = False,
) -> dict[str, Any]:
    """Run RefAdapt-DiT (or RefAdapt-Within+Cross) on FLUX.2-klein-4B."""
    from .flux2_runtime import estimate_flux2_macs, run_flux2_request

    mode = _validate_resolution_mode(resolution_mode)
    if not images:
        raise ValueError("run_flux2_refadapt requires at least one reference image")

    multiple_of = int(pipe.vae_scale_factor) * 2
    hashes = list(image_hashes) if image_hashes is not None else [rgb_sha256(im) for im in images]
    if mode == "native":
        target_w, target_h = resolve_native_canvas(images, multiple_of=multiple_of, max_area=None)
        preserve_native = True
        eff_images = images
        eff_hashes = hashes
    else:
        res = max(multiple_of, (int(mode) // multiple_of) * multiple_of)
        target_w, target_h = res, res
        preserve_native = False
        eff_images = []
        eff_hashes = []
        for im in images:
            iw, ih = im.size
            if res != 512:
                scale = float(res) / 512.0
                nw = max(64, round(iw * scale / multiple_of) * multiple_of)
                nh = max(64, round(ih * scale / multiple_of) * multiple_of)
                im_r = im.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGB")
                eff_images.append(im_r)
                eff_hashes.append(rgb_sha256(im_r))
            else:
                eff_images.append(im)
                eff_hashes.append(rgb_sha256(im))

    # Align FLUX.2 ref images using align_native_wh in native mode without downscaling
    if preserve_native:
        aligned_imgs: list[Image.Image] = []
        eff_hashes = list(eff_hashes)
        for idx, im in enumerate(eff_images):
            orig_w, orig_h = im.size
            nw, nh = align_native_wh(orig_w, orig_h, multiple_of=multiple_of, max_area=None)
            if (nw, nh) != (orig_w, orig_h):
                img_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
                aligned_imgs.append(img_r)
                eff_hashes[idx] = rgb_sha256(img_r)
            else:
                aligned_imgs.append(im)
        eff_images = aligned_imgs

    with install_flux2_refadapt(
        pipe.transformer,
        cfg=cfg_spec,
        num_steps=int(num_inference_steps),
        cross_ref_bank=cross_ref_bank,
        capture_cross_bank=capture_cross_bank,
    ) as ra_stats:
        res_dict = run_flux2_request(
            pipe,
            images=eff_images,
            image_hashes=eff_hashes,
            prompt=prompt,
            height=int(target_h),
            width=int(target_w),
            num_inference_steps=int(num_inference_steps),
            seed=int(seed),
            use_c1_cache=False,
            uninstrumented=True,
            preserve_native_ref_res=preserve_native,
        )

    tok_info = res_dict.get("tokens", {})
    n_txt = int(tok_info.get("n_txt_tokens", 0))
    n_out = int(tok_info.get("n_out_tokens", 0))
    ref_toks = [int(x) for x in tok_info.get("per_ref_tokens", [])]
    all_refs = tuple(range(len(ref_toks)))
    step_refs = [all_refs for _ in range(int(num_inference_steps))]

    mac_nat, mac_meth_base = estimate_flux2_macs(
        pipe.transformer,
        n_txt=n_txt,
        n_out=n_out,
        ref_tokens=ref_toks,
        step_active_refs=step_refs,
        step_kv_refs=step_refs,
        reused_by_step_layer=ra_stats.reused_by_step_layer,
    )
    mac_meth = int(mac_meth_base) + int(ra_stats.probe_overhead_macs)
    mac_speedup = float(mac_nat) / float(mac_meth) if mac_meth > 0 else 1.0
    res_dict["arm"] = "RefAdapt-Within+Cross" if cfg_spec.enable_cross_hybrid else "RefAdapt-Within"
    res_dict["theoretical_native_macs"] = int(mac_nat)
    res_dict["theoretical_method_macs"] = int(mac_meth)
    res_dict["theoretical_macs_speedup"] = float(mac_speedup)
    res_dict["mechanism_valid"] = bool(ra_stats.mechanism_valid)
    res_dict["mechanism_invalid_reason"] = str(ra_stats.mechanism_invalid_reason)
    res_dict["probe_overhead_macs"] = int(ra_stats.probe_overhead_macs)
    res_dict["refadapt_stats"] = ra_stats.to_dict()
    res_dict["action_audit"] = _build_refadapt_action_audit(ra_stats)
    if "geometry" in res_dict and isinstance(res_dict["geometry"], dict):
        res_dict["geometry"]["resolution_mode"] = mode
    else:
        res_dict["geometry"] = {"resolution_mode": mode}
    if capture_cross_bank:
        res_dict["cross_bank"] = ra_stats.captured_cross_bank
    return res_dict


__all__ = [
    "RefAdaptConfig",
    "RefAdaptStats",
    "install_qwen_refadapt",
    "install_flux2_refadapt",
    "run_qwen_refadapt",
    "run_flux2_refadapt",
]
