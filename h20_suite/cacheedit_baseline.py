# SPDX-License-Identifier: Apache-2.0
"""Faithful CacheEdit (Yu et al., PMLR 306 yu26e) multi-round baseline for Qwen-Image-Edit-2509."""

from __future__ import annotations

import contextlib
import gc
import math
import time
import types
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .fused_int8_rope import _alloc_cpu_maybe_pinned
from .metrics import rgb_sha256
from .native_resolution import ResolutionMode, align_native_wh, resolve_native_canvas

ACacheStorage = Literal["cpu_pinned", "cuda"]
CacheEditMode = Literal["capture", "reuse"]


@dataclass
class CacheEditConfig:
    """Configuration for faithful CacheEdit (EARR mask + Sort-Once, Compute-Sparsely)."""

    tau: float = 0.97
    dilation_iters: int = 1
    use_bbox_alignment: bool = True
    full_fallback_ratio: float = 0.95
    acache_storage: ACacheStorage = "cpu_pinned"
    capture_step_stride: int = 1
    max_acache_gib: float = 96.0

    def __post_init__(self) -> None:
        if self.acache_storage not in ("cpu_pinned", "cuda"):
            raise ValueError(f"Invalid acache_storage {self.acache_storage!r}; expected 'cpu_pinned' or 'cuda'")
        if int(self.dilation_iters) < 0:
            raise ValueError(f"dilation_iters must be >= 0, got {self.dilation_iters}")
        if int(self.capture_step_stride) < 1:
            raise ValueError(f"capture_step_stride must be >= 1, got {self.capture_step_stride}")
        if float(self.max_acache_gib) <= 0.0:
            raise ValueError(f"max_acache_gib must be > 0, got {self.max_acache_gib}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_acache_bytes(
    n_cached_calls: int,
    n_layers: int,
    n_noisy: int,
    hidden_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Estimate host/device bytes required for Round-1 Acache layer outputs."""
    return int(
        max(0, int(n_cached_calls))
        * max(0, int(n_layers))
        * max(0, int(n_noisy))
        * max(0, int(hidden_dim))
        * max(1, int(dtype_bytes))
    )


def _read_available_host_ram_gib() -> float | None:
    """Read MemAvailable in GiB from /proc/meminfo, returning None if unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        return None
    return None


@dataclass
class CacheEditRoundCache:
    """Single-case streaming round cache storing Round-1 step-0 activation and layer outputs."""

    storage: ACacheStorage = "cpu_pinned"
    step0_final_act: torch.Tensor | None = None
    target_grid_hw: tuple[int, int] | None = None
    acache: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    pin_memory_enabled: bool = True

    def __post_init__(self) -> None:
        if self.storage not in ("cpu_pinned", "cuda"):
            raise ValueError(f"Invalid storage {self.storage!r}; expected 'cpu_pinned' or 'cuda'")
        if self.storage == "cuda":
            self.pin_memory_enabled = False

    def _store_bf16_tensor(self, tensor_tgt: torch.Tensor) -> torch.Tensor:
        t = tensor_tgt.detach()
        if t.dtype != torch.bfloat16:
            t = t.to(dtype=torch.bfloat16)
        if not t.is_contiguous():
            t = t.contiguous()
        if t.ndim != 3 or t.shape[0] != 1:
            raise ValueError(f"Expected [1, N_tgt, D] tensor, got {tuple(t.shape)}")
        if self.storage == "cuda":
            if t.device.type != "cuda":
                raise ValueError(f"storage='cuda' requires a CUDA tensor, got device={t.device}")
            return t.clone()
        use_pin = bool(self.pin_memory_enabled and torch.cuda.is_available())
        dst, actual_pin = _alloc_cpu_maybe_pinned(tuple(t.shape), dtype=torch.bfloat16, pin_memory=use_pin)
        if self.pin_memory_enabled and torch.cuda.is_available() and not actual_pin:
            self.pin_memory_enabled = False
        dst.copy_(t, non_blocking=False)
        return dst

    def put_step0_final_act(self, tensor_tgt: torch.Tensor) -> None:
        """Store Round-1 step-0 branch-0 final-layer target output ``[1, N_tgt, D]`` in bfloat16."""
        self.step0_final_act = self._store_bf16_tensor(tensor_tgt)

    def put_layer_output(self, call_idx: int, layer_idx: int, tensor_tgt: torch.Tensor) -> None:
        """Store Round-1 layer ``(call_idx, layer_idx)`` target output ``[1, N_tgt, D]`` in bfloat16."""
        self.acache[(int(call_idx), int(layer_idx))] = self._store_bf16_tensor(tensor_tgt)

    def _slice_static_cpu(
        self,
        cached: torch.Tensor,
        static_ids: torch.Tensor,
        *,
        pin: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        ids_cpu = static_ids if static_ids.device.type == "cpu" else static_ids.detach().to(device="cpu")
        if ids_cpu.dtype != torch.long:
            ids_cpu = ids_cpu.to(dtype=torch.long)
        if pin:
            dst, actual_pin = _alloc_cpu_maybe_pinned(
                (cached.shape[0], int(ids_cpu.numel()), cached.shape[2]),
                dtype=cached.dtype,
                pin_memory=True,
            )
            torch.index_select(cached, 1, ids_cpu, out=dst)
            return dst, actual_pin
        return cached[:, ids_cpu].contiguous(), False

    def prefetch_layer_static(
        self,
        call_idx: int,
        layer_idx: int,
        static_ids: torch.Tensor,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        h2d_stream: Any | None = None,
    ) -> tuple[torch.Tensor, Any | None, float]:
        """Slice static tokens on CPU and asynchronously prefetch to ``device`` when pinned + CUDA."""
        cached = self.acache[(int(call_idx), int(layer_idx))]
        target_dev = torch.device(device)
        if static_ids.numel() == 0:
            empty = torch.empty((cached.shape[0], 0, cached.shape[2]), device=target_dev, dtype=dtype)
            return empty, None, 0.0

        if cached.device == target_dev:
            ids_dev = static_ids if static_ids.device == target_dev else static_ids.to(device=target_dev)
            if ids_dev.dtype != torch.long:
                ids_dev = ids_dev.to(dtype=torch.long)
            out = cached[:, ids_dev]
            if out.dtype != dtype:
                out = out.to(dtype=dtype)
            return out, None, 0.0

        t0 = time.perf_counter()
        use_async = (
            target_dev.type == "cuda"
            and torch.cuda.is_available()
            and h2d_stream is not None
            and cached.device.type == "cpu"
            and cached.is_pinned()
        )
        if use_async:
            sliced_cpu, actual_pin = self._slice_static_cpu(cached, static_ids, pin=True)
            if actual_pin:
                with torch.cuda.stream(h2d_stream):
                    dev_tensor = sliced_cpu.to(device=target_dev, dtype=dtype, non_blocking=True)
                ready_event = h2d_stream.record_event()
                copy_s = float(time.perf_counter() - t0)
                return dev_tensor, ready_event, copy_s
            dev_tensor = sliced_cpu.to(device=target_dev, dtype=dtype, non_blocking=False)
            if target_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(target_dev)
            copy_s = float(time.perf_counter() - t0)
            return dev_tensor, None, copy_s

        if cached.device.type == "cpu":
            sliced_src, _ = self._slice_static_cpu(cached, static_ids, pin=False)
        else:
            ids_src = static_ids if static_ids.device == cached.device else static_ids.to(device=cached.device)
            if ids_src.dtype != torch.long:
                ids_src = ids_src.to(dtype=torch.long)
            sliced_src = cached[:, ids_src].contiguous()
        dev_tensor = sliced_src.to(device=target_dev, dtype=dtype, non_blocking=False)
        if target_dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(target_dev)
        copy_s = float(time.perf_counter() - t0)
        return dev_tensor, None, copy_s

    def get_layer_static(
        self,
        call_idx: int,
        layer_idx: int,
        static_ids: torch.Tensor,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        prefetched: tuple[torch.Tensor, Any | None, float] | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Return Round-1 cached static target outputs ``[1, |Omega_N|, D]`` and measured ``h2d_s``."""
        cached = self.acache[(int(call_idx), int(layer_idx))]
        target_dev = torch.device(device)
        if static_ids.numel() == 0:
            return torch.empty((cached.shape[0], 0, cached.shape[2]), device=target_dev, dtype=dtype), 0.0

        if prefetched is not None:
            dev_tensor, ready_event, copy_s = prefetched
            t_wait0 = time.perf_counter()
            if ready_event is not None and target_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(target_dev).wait_event(ready_event)
            if dev_tensor.device != target_dev or dev_tensor.dtype != dtype:
                dev_tensor = dev_tensor.to(device=target_dev, dtype=dtype)
            wait_s = float(time.perf_counter() - t_wait0)
            return dev_tensor, float(copy_s) + wait_s

        if cached.device == target_dev:
            ids_dev = static_ids if static_ids.device == target_dev else static_ids.to(device=target_dev)
            if ids_dev.dtype != torch.long:
                ids_dev = ids_dev.to(dtype=torch.long)
            out = cached[:, ids_dev]
            if out.dtype != dtype:
                out = out.to(dtype=dtype)
            return out, 0.0

        t0 = time.perf_counter()
        if cached.device.type == "cpu":
            sliced_src, _ = self._slice_static_cpu(cached, static_ids, pin=False)
        else:
            ids_src = static_ids if static_ids.device == cached.device else static_ids.to(device=cached.device)
            if ids_src.dtype != torch.long:
                ids_src = ids_src.to(dtype=torch.long)
            sliced_src = cached[:, ids_src].contiguous()
        out = sliced_src.to(device=target_dev, dtype=dtype, non_blocking=False)
        if target_dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(target_dev)
        h2d_s = float(time.perf_counter() - t0)
        return out, h2d_s

    def total_bytes(self) -> int:
        total = sum(int(t.numel() * t.element_size()) for t in self.acache.values())
        if self.step0_final_act is not None:
            total += int(self.step0_final_act.numel() * self.step0_final_act.element_size())
        return int(total)

    @property
    def is_pinned_all(self) -> bool:
        if self.storage != "cpu_pinned" or not self.pin_memory_enabled:
            return False
        tensors = list(self.acache.values())
        if self.step0_final_act is not None and self.step0_final_act.device.type == "cpu":
            tensors.append(self.step0_final_act)
        return all(bool(t.is_pinned()) for t in tensors)

    def clear(self) -> None:
        self.acache.clear()
        self.step0_final_act = None
        self.target_grid_hw = None


def compute_earr_edit_mask(
    h_curr: torch.Tensor,
    h_prev: torch.Tensor,
    grid_hw: tuple[int, int],
    *,
    tau: float = 0.97,
    dilation_iters: int = 1,
    use_bbox_alignment: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Phase 1 EARR: detect editable vs static target tokens from step-0 final-layer activations."""
    hc = h_curr.detach()
    hp = h_prev.detach()
    if hc.ndim == 3:
        if hc.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for h_curr, got {tuple(hc.shape)}")
        hc = hc[0]
    if hp.ndim == 3:
        if hp.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for h_prev, got {tuple(hp.shape)}")
        hp = hp[0]
    if hc.ndim != 2 or hp.ndim != 2 or hc.shape != hp.shape:
        raise ValueError(f"Shape mismatch between h_curr {tuple(h_curr.shape)} and h_prev {tuple(h_prev.shape)}")

    h_lat, w_lat = int(grid_hw[0]), int(grid_hw[1])
    n_tgt = h_lat * w_lat
    if h_lat <= 0 or w_lat <= 0 or int(hc.shape[0]) != n_tgt:
        raise ValueError(f"Token count {hc.shape[0]} does not match grid_hw=({h_lat}, {w_lat})")

    hp_dev = hp if hp.device == hc.device else hp.to(device=hc.device)
    cos_sim = F.cosine_similarity(hc.float(), hp_dev.float(), dim=-1)  # [N_tgt]
    mask_raw = (cos_sim < float(tau)).view(h_lat, w_lat)
    raw_editable_ratio = float(mask_raw.sum().item()) / float(n_tgt)

    mask = mask_raw
    if int(dilation_iters) > 0:
        m_f = mask.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        for _ in range(int(dilation_iters)):
            m_f = F.max_pool2d(m_f, kernel_size=3, stride=1, padding=1)
        mask = m_f[0, 0] > 0.5

    bbox_xyxy: list[int] | None = None
    nz = torch.nonzero(mask, as_tuple=False)
    if nz.numel() > 0:
        r0 = int(nz[:, 0].min().item())
        r1 = int(nz[:, 0].max().item())
        c0 = int(nz[:, 1].min().item())
        c1 = int(nz[:, 1].max().item())
        if use_bbox_alignment:
            mask = mask.clone()
            mask[r0 : r1 + 1, c0 : c1 + 1] = True
        bbox_xyxy = [c0, r0, c1, r1]

    # Safety floor: ensure at least 1 editable token
    if not bool(mask.any().item()):
        idx_min = int(torch.argmin(cos_sim).item())
        r_min, c_min = divmod(idx_min, w_lat)
        mask = mask.clone()
        mask[r_min, c_min] = True
        bbox_xyxy = [c_min, r_min, c_min, r_min]

    flat_mask = mask.reshape(-1)
    editable_ids = torch.nonzero(flat_mask, as_tuple=False).flatten().to(dtype=torch.long)
    static_ids = torch.nonzero(~flat_mask, as_tuple=False).flatten().to(dtype=torch.long)

    final_editable_ratio = float(editable_ids.numel()) / float(n_tgt)
    static_replay_ratio = float(static_ids.numel()) / float(n_tgt)
    stats = {
        "raw_editable_ratio": raw_editable_ratio,
        "final_editable_ratio": final_editable_ratio,
        "static_replay_ratio": static_replay_ratio,
        "mean_cos_sim": float(cos_sim.mean().item()),
        "min_cos_sim": float(cos_sim.min().item()),
        "bbox_xyxy": bbox_xyxy,
    }
    return editable_ids, static_ids, stats


def _qwen_root_linear_macs(model: Any, n_image: int, n_text: int, time_rows: int, batch: int = 1) -> int:
    total = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name in ("img_in", "proj_out"):
            rows = n_image
        elif name == "txt_in":
            rows = n_text
        elif name.startswith("time_text_embed."):
            rows = time_rows
        elif name.startswith("norm_out."):
            rows = 1
        else:
            continue
        total += int(batch) * int(rows) * int(module.in_features) * int(module.out_features)
    return int(total)


def _qwen_block_call_macs(
    model: Any,
    *,
    n_text: int,
    n_img_full: int,
    n_act: int,
    time_rows: int,
    batch: int = 1,
) -> int:
    """Compute exact 60-layer block linear + attention MACs for dense or CacheEdit-sparse call."""
    block_linear = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or not name.startswith("transformer_blocks."):
            continue
        _, _, rest = name.partition(".")
        _, _, tail = rest.partition(".")
        if tail.startswith("img_mod."):
            rows = time_rows
        elif tail.startswith("txt_mod."):
            rows = 1
        elif tail.startswith("txt_mlp.") or any(
            tok in tail for tok in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
        ):
            rows = n_text
        elif tail.startswith("attn.to_k") or tail.startswith("attn.to_v"):
            rows = n_img_full
        elif tail.startswith("attn.to_q") or tail.startswith("attn.to_out") or tail.startswith("img_mlp."):
            rows = n_act
        elif tail.startswith("attn."):
            rows = n_act
        else:
            raise ValueError(f"Unaccounted Qwen block linear module: {name}")
        block_linear += int(batch) * int(rows) * int(module.in_features) * int(module.out_features)

    blocks = list(model.transformer_blocks)
    n_blocks = len(blocks)
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and getattr(cfg_obj, "attention_head_dim", None) is not None:
        head_dim = int(cfg_obj.attention_head_dim)
        heads = int(getattr(model, "inner_dim", heads_in := int(blocks[0].attn.heads) * head_dim)) // head_dim
        del heads_in
    else:
        heads = int(blocks[0].attn.heads)
        head_dim = int(blocks[0].attn.to_q.out_features) // heads

    seq_q = int(n_text) + int(n_act)
    seq_k = int(n_text) + int(n_img_full)
    attn_macs = int(2 * batch * n_blocks * seq_q * seq_k * heads * head_dim)
    return int(block_linear + attn_macs)


@dataclass
class CacheEditRunStats:
    """Live instrumentation & summary state attached by ``install_qwen_cacheedit``."""

    mode: CacheEditMode
    cfg: CacheEditConfig
    num_steps: int
    cfg_branches: int
    n_layers: int
    call_idx: int = -1
    n_noisy: int | None = None
    n_ref: int = 0
    target_grid_hw: tuple[int, int] | None = None

    mask_computed: bool = False
    fallback_to_dense: bool = False
    mask_stats: dict[str, Any] = field(default_factory=dict)
    editable_ids: torch.Tensor | None = None
    static_ids: torch.Tensor | None = None
    editable_ids_cpu: torch.Tensor | None = None
    static_ids_cpu: torch.Tensor | None = None
    perm: torch.Tensor | None = None
    inv_perm: torch.Tensor | None = None

    # Per-step precomputed permuted RoPE / modulate_index
    step_is_sparse: bool = False
    perm_img_freqs: torch.Tensor | None = None
    act_freqs: torch.Tensor | None = None
    txt_freqs: torch.Tensor | None = None
    perm_mod_idx: torch.Tensor | None = None
    act_mod_idx: torch.Tensor | None = None
    stat_mod_idx: torch.Tensor | None = None

    # Counters & MACs
    captured_step0: bool = False
    captured_calls: set[int] = field(default_factory=set)
    dense_calls: int = 0
    sparse_calls: int = 0
    dense_steps: set[int] = field(default_factory=set)
    sparse_steps: set[int] = field(default_factory=set)
    sparse_blocks_executed: int = 0
    acache_h2d_s: float = 0.0
    theoretical_native_macs: int = 0
    theoretical_method_macs: int = 0
    mac_cache: dict[tuple[int, int, int, int], int] = field(default_factory=dict)
    h2d_stream: Any | None = None
    prefetched_layers: dict[tuple[int, int], tuple[torch.Tensor, Any | None, float]] = field(
        default_factory=dict
    )

    def _call_macs(self, model: Any, *, n_text: int, n_img_full: int, n_act: int, batch: int) -> int:
        key = (int(n_text), int(n_img_full), int(n_act), int(batch))
        cached = self.mac_cache.get(key)
        if cached is not None:
            return cached
        time_rows = 2 if bool(getattr(model, "zero_cond_t", False)) else 1
        root = _qwen_root_linear_macs(model, n_img_full, n_text, time_rows, batch=batch)
        blk = _qwen_block_call_macs(
            model,
            n_text=n_text,
            n_img_full=n_img_full,
            n_act=n_act,
            time_rows=time_rows,
            batch=batch,
        )
        val = int(root + blk)
        self.mac_cache[key] = val
        return val

    def summary(self, cache: CacheEditRoundCache) -> dict[str, Any]:
        speedup = (
            float(self.theoretical_native_macs) / float(self.theoretical_method_macs)
            if self.theoretical_method_macs > 0
            else 1.0
        )
        n_dyn = int(self.editable_ids_cpu.numel()) if self.editable_ids_cpu is not None else 0
        n_stat = int(self.static_ids_cpu.numel()) if self.static_ids_cpu is not None else 0
        expected_calls = int(self.num_steps) * int(self.cfg_branches)
        if self.mode == "reuse":
            if self.fallback_to_dense:
                valid = (
                    self.mask_computed
                    and self.sparse_calls == 0
                    and self.dense_calls == expected_calls
                )
            else:
                valid = (
                    self.mask_computed
                    and self.n_noisy is not None
                    and (n_dyn + n_stat == int(self.n_noisy))
                    and self.sparse_calls > 0
                    and self.sparse_blocks_executed > 0
                    and self.dense_calls >= int(self.cfg_branches)
                )
        else:
            valid = self.captured_step0 and (self.num_steps <= 1 or len(cache.acache) > 0)

        return {
            "mode": self.mode,
            "tau": float(self.cfg.tau),
            "dilation_iters": int(self.cfg.dilation_iters),
            "use_bbox_alignment": bool(self.cfg.use_bbox_alignment),
            "full_fallback_ratio": float(self.cfg.full_fallback_ratio),
            "acache_storage": self.cfg.acache_storage,
            "capture_step_stride": int(self.cfg.capture_step_stride),
            "raw_editable_ratio": self.mask_stats.get("raw_editable_ratio"),
            "final_editable_ratio": self.mask_stats.get("final_editable_ratio"),
            "static_replay_ratio": self.mask_stats.get("static_replay_ratio"),
            "mean_cos_sim": self.mask_stats.get("mean_cos_sim"),
            "min_cos_sim": self.mask_stats.get("min_cos_sim"),
            "bbox_xyxy": self.mask_stats.get("bbox_xyxy"),
            "fallback_to_dense": bool(self.fallback_to_dense),
            "acache_bytes": int(cache.total_bytes()),
            "acache_is_pinned_all": bool(cache.is_pinned_all),
            "acache_h2d_s": float(self.acache_h2d_s),
            "mechanism_valid": bool(valid),
            "n_noisy": self.n_noisy,
            "n_ref": int(self.n_ref),
            "n_dyn": n_dyn,
            "n_stat": n_stat,
            "target_grid_hw": list(self.target_grid_hw) if self.target_grid_hw is not None else None,
            "dense_calls": int(self.dense_calls),
            "sparse_calls": int(self.sparse_calls),
            "captured_calls": int(len(self.captured_calls)),
            "sparse_blocks_executed": int(self.sparse_blocks_executed),
            "theoretical_native_macs": int(self.theoretical_native_macs),
            "theoretical_method_macs": int(self.theoretical_method_macs),
            "theoretical_macs_speedup": float(speedup),
        }


def _rotate_qwen_compat(tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    from diffusers.models.transformers import transformer_qwenimage as native

    return native.apply_rotary_emb_qwen(tensor, freqs, use_real=False)


def _sparse_cacheedit_block_forward(
    block: Any,
    layer_idx: int,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    state: CacheEditRunStats,
    cache: CacheEditRoundCache,
    *,
    attention_mask: torch.Tensor | None = None,
    modulate_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one Qwen block under CacheEdit Sort-Once, Compute-Sparsely semantics."""
    from diffusers.models.transformers import transformer_qwenimage as native

    assert state.n_noisy is not None
    assert state.perm is not None and state.inv_perm is not None
    assert state.editable_ids is not None and state.static_ids is not None

    n_noisy = int(state.n_noisy)
    n_dyn = int(state.editable_ids.numel())
    n_layers = int(state.n_layers)
    call_idx = int(state.call_idx)

    # Sort Once at layer 0 entry (ref tokens hidden_states[:, n_noisy:] stay untouched)
    if layer_idx == 0:
        if state.perm.device != hidden_states.device:
            state.perm = state.perm.to(device=hidden_states.device)
            state.inv_perm = state.inv_perm.to(device=hidden_states.device)
            state.editable_ids = state.editable_ids.to(device=hidden_states.device)
            state.static_ids = state.static_ids.to(device=hidden_states.device)

        hs_tgt_perm = hidden_states[:, :n_noisy][:, state.perm]
        hidden_states = (
            torch.cat([hs_tgt_perm, hidden_states[:, n_noisy:]], dim=1)
            if hidden_states.shape[1] > n_noisy
            else hs_tgt_perm
        )

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            perm_img_freqs = (
                torch.cat([img_freqs[state.perm], img_freqs[n_noisy:]], dim=0)
                if img_freqs.shape[0] > n_noisy
                else img_freqs[state.perm]
            )
            act_freqs = (
                torch.cat([perm_img_freqs[:n_dyn], perm_img_freqs[n_noisy:]], dim=0)
                if perm_img_freqs.shape[0] > n_noisy
                else perm_img_freqs[:n_dyn]
            )
            state.perm_img_freqs = perm_img_freqs
            state.act_freqs = act_freqs
            state.txt_freqs = txt_freqs
        else:
            state.perm_img_freqs = None
            state.act_freqs = None
            state.txt_freqs = None

        if modulate_index is not None:
            perm_mod = (
                torch.cat([modulate_index[:, state.perm], modulate_index[:, n_noisy:]], dim=1)
                if modulate_index.shape[1] > n_noisy
                else modulate_index[:, state.perm]
            )
            state.perm_mod_idx = perm_mod
            state.act_mod_idx = (
                torch.cat([perm_mod[:, :n_dyn], perm_mod[:, n_noisy:]], dim=1)
                if perm_mod.shape[1] > n_noisy
                else perm_mod[:, :n_dyn]
            )
            state.stat_mod_idx = perm_mod[:, n_dyn:n_noisy]
        else:
            state.perm_mod_idx = None
            state.act_mod_idx = None
            state.stat_mod_idx = None

    # Split permuted image stream: [X_dyn, X_stat, X_ref]
    ids_for_h2d = state.static_ids_cpu if state.static_ids_cpu is not None else state.static_ids
    if state.h2d_stream is not None and ids_for_h2d.numel() > 0:
        if layer_idx == 0 and (call_idx, 0) not in state.prefetched_layers:
            state.prefetched_layers[(call_idx, 0)] = cache.prefetch_layer_static(
                call_idx,
                0,
                ids_for_h2d,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
                h2d_stream=state.h2d_stream,
            )
        if layer_idx + 1 < n_layers and (call_idx, layer_idx + 1) not in state.prefetched_layers:
            state.prefetched_layers[(call_idx, layer_idx + 1)] = cache.prefetch_layer_static(
                call_idx,
                layer_idx + 1,
                ids_for_h2d,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
                h2d_stream=state.h2d_stream,
            )

    x_dyn = hidden_states[:, :n_dyn]
    x_stat = hidden_states[:, n_dyn:n_noisy]
    has_ref = hidden_states.shape[1] > n_noisy
    x_act = torch.cat([x_dyn, hidden_states[:, n_noisy:]], dim=1) if has_ref else x_dyn

    img_mod_params = block.img_mod(temb)
    txt_temb = torch.chunk(temb, 2, dim=0)[0] if getattr(block, "zero_cond_t", False) else temb
    txt_mod_params = block.txt_mod(txt_temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    act_norm1, act_gate1 = block._modulate(block.img_norm1(x_act), img_mod1, state.act_mod_idx)
    stat_norm1, _ = block._modulate(block.img_norm1(x_stat), img_mod1, state.stat_mod_idx)
    txt_norm1, txt_gate1 = block._modulate(block.txt_norm1(encoder_hidden_states), txt_mod1)

    attn = block.attn
    heads = int(attn.heads)

    # Sparse Q on X_act ONLY; Dense K/V over [X_dyn, X_stat, X_ref] (no to_q/to_out/img_mlp on X_stat)
    q_act = attn.to_q(act_norm1).unflatten(-1, (heads, -1))
    k_act = attn.to_k(act_norm1).unflatten(-1, (heads, -1))
    v_act = attn.to_v(act_norm1).unflatten(-1, (heads, -1))
    k_stat = attn.to_k(stat_norm1).unflatten(-1, (heads, -1))
    v_stat = attn.to_v(stat_norm1).unflatten(-1, (heads, -1))

    q_txt = attn.add_q_proj(txt_norm1).unflatten(-1, (heads, -1))
    k_txt = attn.add_k_proj(txt_norm1).unflatten(-1, (heads, -1))
    v_txt = attn.add_v_proj(txt_norm1).unflatten(-1, (heads, -1))

    k_full = (
        torch.cat([k_act[:, :n_dyn], k_stat, k_act[:, n_dyn:]], dim=1)
        if has_ref
        else torch.cat([k_act, k_stat], dim=1)
    )
    v_full = (
        torch.cat([v_act[:, :n_dyn], v_stat, v_act[:, n_dyn:]], dim=1)
        if has_ref
        else torch.cat([v_act, v_stat], dim=1)
    )

    if getattr(attn, "norm_q", None) is not None:
        q_act = attn.norm_q(q_act)
    if getattr(attn, "norm_k", None) is not None:
        k_full = attn.norm_k(k_full)
    if getattr(attn, "norm_added_q", None) is not None:
        q_txt = attn.norm_added_q(q_txt)
    if getattr(attn, "norm_added_k", None) is not None:
        k_txt = attn.norm_added_k(k_txt)

    if state.perm_img_freqs is not None and state.act_freqs is not None and state.txt_freqs is not None:
        q_act = _rotate_qwen_compat(q_act, state.act_freqs)
        k_full = _rotate_qwen_compat(k_full, state.perm_img_freqs)
        q_txt = _rotate_qwen_compat(q_txt, state.txt_freqs)
        k_txt = _rotate_qwen_compat(k_txt, state.txt_freqs)

    n_txt = int(encoder_hidden_states.shape[1])
    joint_q = torch.cat([q_txt, q_act], dim=1)
    joint_k = torch.cat([k_txt, k_full], dim=1)
    joint_v = torch.cat([v_txt, v_full], dim=1)

    attn_out = native.dispatch_attention_fn(
        joint_q,
        joint_k,
        joint_v,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    attn_out = attn_out.flatten(2, 3).to(q_act.dtype)
    txt_attn_out = attn.to_add_out(attn_out[:, :n_txt].contiguous())
    act_attn_out = attn.to_out[0](attn_out[:, n_txt:].contiguous())
    if len(attn.to_out) > 1:
        act_attn_out = attn.to_out[1](act_attn_out)

    x_act = x_act + act_gate1 * act_attn_out
    encoder_out = encoder_hidden_states + txt_gate1 * txt_attn_out

    # Sparse FFN ONLY on X_act (plus text FFN)
    act_norm2, act_gate2 = block._modulate(block.img_norm2(x_act), img_mod2, state.act_mod_idx)
    x_act = x_act + act_gate2 * block.img_mlp(act_norm2)

    txt_norm2, txt_gate2 = block._modulate(block.txt_norm2(encoder_out), txt_mod2)
    encoder_out = encoder_out + txt_gate2 * block.txt_mlp(txt_norm2)

    if encoder_out.dtype == torch.float16:
        encoder_out = encoder_out.clip(-65504, 65504)
    if x_act.dtype == torch.float16:
        x_act = x_act.clip(-65504, 65504)

    # Inject Round-1 cached output for static target tokens X_stat
    pref = state.prefetched_layers.pop((call_idx, layer_idx), None)
    x_stat_cached, h2d_s = cache.get_layer_static(
        call_idx,
        layer_idx,
        ids_for_h2d,
        device=x_act.device,
        dtype=x_act.dtype,
        prefetched=pref,
    )
    state.acache_h2d_s += float(h2d_s)

    if has_ref:
        hs_out = torch.cat([x_act[:, :n_dyn], x_stat_cached, x_act[:, n_dyn:]], dim=1)
    else:
        hs_out = torch.cat([x_act, x_stat_cached], dim=1)

    # Inverse Permute once at layer L-1 exit (before norm_out/proj_out)
    if layer_idx == n_layers - 1:
        hs_tgt_canon = hs_out[:, :n_noisy][:, state.inv_perm]
        hs_out = torch.cat([hs_tgt_canon, hs_out[:, n_noisy:]], dim=1) if has_ref else hs_tgt_canon

    state.sparse_blocks_executed += 1
    return encoder_out, hs_out


@contextlib.contextmanager
def install_qwen_cacheedit(
    model: Any,
    *,
    mode: CacheEditMode,
    cache: CacheEditRoundCache,
    cfg: CacheEditConfig,
    num_steps: int,
    cfg_branches: int = 1,
    n_noisy: int | None = None,
    target_grid_hw: tuple[int, int] | None = None,
):
    """Install CacheEdit capture or reuse hooks on ``QwenImageTransformer2DModel`` and restore on exit."""
    if mode not in ("capture", "reuse"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'capture' or 'reuse'")
    if int(num_steps) < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if int(cfg_branches) < 1:
        raise ValueError(f"cfg_branches must be >= 1, got {cfg_branches}")

    blocks = list(model.transformer_blocks)
    n_layers = len(blocks)
    if n_layers == 0:
        raise ValueError("model.transformer_blocks is empty")

    init_grid_hw = (int(target_grid_hw[0]), int(target_grid_hw[1])) if target_grid_hw is not None else None
    init_n_noisy = int(n_noisy) if n_noisy is not None else (
        int(init_grid_hw[0]) * int(init_grid_hw[1]) if init_grid_hw is not None else None
    )

    state = CacheEditRunStats(
        mode=mode,
        cfg=cfg,
        num_steps=int(num_steps),
        cfg_branches=int(cfg_branches),
        n_layers=n_layers,
        n_noisy=init_n_noisy,
        target_grid_hw=init_grid_hw if init_grid_hw is not None else cache.target_grid_hw,
    )

    def _extract_forward_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any, Any]:
        hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        enc = kwargs.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
        shapes = kwargs.get("img_shapes", args[4] if len(args) > 4 else None)
        return hs, enc, shapes

    def on_pre_forward(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hs, enc, shapes = _extract_forward_inputs(args, kwargs)
        if shapes is not None and len(shapes) > 0 and len(shapes[0]) > 0:
            tgt_shape = shapes[0][0]
            if state.n_noisy is None:
                state.n_noisy = int(math.prod(tgt_shape))
            if state.target_grid_hw is None and len(tgt_shape) >= 3:
                state.target_grid_hw = (int(tgt_shape[1]), int(tgt_shape[2]))
        if state.n_noisy is None and state.target_grid_hw is not None:
            state.n_noisy = int(state.target_grid_hw[0]) * int(state.target_grid_hw[1])
        if state.n_noisy is None:
            raise RuntimeError("CacheEdit could not determine n_noisy; pass img_shapes or n_noisy/target_grid_hw.")
        if state.target_grid_hw is None:
            raise RuntimeError("CacheEdit could not determine target_grid_hw; pass img_shapes or target_grid_hw.")
        if mode == "capture" and cache.target_grid_hw is None:
            cache.target_grid_hw = state.target_grid_hw

        n_img_full = int(hs.shape[1]) if hs is not None else int(state.n_noisy)
        state.n_ref = max(0, n_img_full - int(state.n_noisy))
        n_text = int(enc.shape[1]) if enc is not None else 0
        batch = int(hs.shape[0]) if hs is not None else 1

        state.call_idx += 1
        call = int(state.call_idx)
        step_idx = call // int(state.cfg_branches)
        state.prefetched_layers.clear()

        if (
            mode == "reuse"
            and state.h2d_stream is None
            and hs is not None
            and hs.device.type == "cuda"
            and cache.storage == "cpu_pinned"
            and cache.pin_memory_enabled
            and torch.cuda.is_available()
        ):
            state.h2d_stream = torch.cuda.Stream(device=hs.device)

        state.step_is_sparse = (
            mode == "reuse"
            and not state.fallback_to_dense
            and step_idx >= 1
            and state.perm is not None
            and state.static_ids is not None
            and int(state.static_ids.numel()) > 0
            and all((call, l) in cache.acache for l in range(n_layers))
        )

        dense_macs = state._call_macs(model, n_text=n_text, n_img_full=n_img_full, n_act=n_img_full, batch=batch)
        state.theoretical_native_macs += dense_macs
        if state.step_is_sparse:
            n_dyn = int(state.editable_ids.numel()) if state.editable_ids is not None else int(state.n_noisy)
            n_act = n_dyn + int(state.n_ref)
            sparse_macs = state._call_macs(model, n_text=n_text, n_img_full=n_img_full, n_act=n_act, batch=batch)
            state.theoretical_method_macs += sparse_macs
            state.sparse_calls += 1
            state.sparse_steps.add(step_idx)
        else:
            state.theoretical_method_macs += dense_macs
            state.dense_calls += 1
            state.dense_steps.add(step_idx)

    def make_block_forward(layer_idx: int, orig_fn: Any):
        def forward(
            module: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_mask: torch.Tensor = None,
            temb: torch.Tensor = None,
            image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
            modulate_index: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del module
            call = int(state.call_idx)
            step_idx = call // int(state.cfg_branches)
            branch_idx = call % int(state.cfg_branches)
            assert state.n_noisy is not None
            n_tgt = int(state.n_noisy)

            if state.step_is_sparse:
                mask = (joint_attention_kwargs or {}).get("attention_mask")
                return _sparse_cacheedit_block_forward(
                    blocks[layer_idx],
                    layer_idx,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb,
                    state,
                    cache,
                    attention_mask=mask,
                    modulate_index=modulate_index,
                )

            enc_out, img_out = orig_fn(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
                modulate_index=modulate_index,
            )

            if mode == "capture":
                if step_idx == 0 and branch_idx == 0 and layer_idx == n_layers - 1:
                    cache.put_step0_final_act(img_out[:, :n_tgt, :])
                    state.captured_step0 = True
                elif step_idx >= 1 and ((step_idx - 1) % int(cfg.capture_step_stride) == 0):
                    cache.put_layer_output(call, layer_idx, img_out[:, :n_tgt, :])
                    state.captured_calls.add(call)
            elif mode == "reuse":
                if step_idx == 0 and branch_idx == 0 and layer_idx == n_layers - 1:
                    if cache.step0_final_act is None:
                        raise RuntimeError("CacheEdit reuse requires cache.step0_final_act from Round 1 capture.")
                    assert state.target_grid_hw is not None
                    ed_ids, st_ids, mask_stats = compute_earr_edit_mask(
                        img_out[:, :n_tgt, :],
                        cache.step0_final_act,
                        state.target_grid_hw,
                        tau=cfg.tau,
                        dilation_iters=cfg.dilation_iters,
                        use_bbox_alignment=cfg.use_bbox_alignment,
                    )
                    state.editable_ids = ed_ids.to(device=img_out.device)
                    state.static_ids = st_ids.to(device=img_out.device)
                    state.editable_ids_cpu = ed_ids.detach().cpu()
                    state.static_ids_cpu = st_ids.detach().cpu()
                    state.perm = torch.cat([state.editable_ids, state.static_ids], dim=0)
                    state.inv_perm = torch.argsort(state.perm)
                    state.mask_stats = dict(mask_stats)
                    state.mask_computed = True
                    edit_ratio = float(ed_ids.numel()) / float(max(1, n_tgt))
                    if edit_ratio >= float(cfg.full_fallback_ratio):
                        state.fallback_to_dense = True

            return enc_out, img_out

        return forward

    saved_blocks: list[tuple[Any, Any]] = []
    for idx, blk in enumerate(blocks):
        saved_blocks.append((blk, blk.forward))
        blk.forward = types.MethodType(make_block_forward(idx, blk.forward), blk)

    pre_h = model.register_forward_pre_hook(on_pre_forward, with_kwargs=True)
    try:
        yield state
    finally:
        state.prefetched_layers.clear()
        state.h2d_stream = None
        pre_h.remove()
        for blk, orig_fn in saved_blocks:
            blk.forward = orig_fn


def compute_ghosting_boundary_l1(
    cand_img: Image.Image | None,
    ref_img: Image.Image | None,
    editable_ids: torch.Tensor | None,
    grid_hw: tuple[int, int] | None,
    *,
    band_px: int = 16,
) -> float | None:
    """Compute mean RGB L1 difference in [0, 1] on the boundary ring around ``Omega_E``."""
    if cand_img is None or ref_img is None or editable_ids is None or grid_hw is None:
        return None
    h_lat, w_lat = int(grid_hw[0]), int(grid_hw[1])
    if h_lat <= 0 or w_lat <= 0:
        return None
    n_tgt = h_lat * w_lat
    ids = editable_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if ids.numel() == 0 or ids.numel() >= n_tgt:
        return None

    cand_arr = np.asarray(cand_img.convert("RGB"), dtype=np.float32) / 255.0
    ref_arr = np.asarray(ref_img.convert("RGB"), dtype=np.float32) / 255.0
    if cand_arr.shape != ref_arr.shape:
        raise ValueError(f"Image shape mismatch: {cand_arr.shape} vs {ref_arr.shape}")

    h_rgb, w_rgb = int(cand_arr.shape[0]), int(cand_arr.shape[1])
    mask_flat = torch.zeros(n_tgt, dtype=torch.bool)
    mask_flat[ids] = True
    mask_lat = mask_flat.view(1, 1, h_lat, w_lat).float()
    mask_rgb = F.interpolate(mask_lat, size=(h_rgb, w_rgb), mode="nearest")

    radius = max(1, int(band_px) // 2)
    ksize = 2 * radius + 1
    dilated = F.max_pool2d(mask_rgb, kernel_size=ksize, stride=1, padding=radius)
    eroded = 1.0 - F.max_pool2d(1.0 - mask_rgb, kernel_size=ksize, stride=1, padding=radius)
    ring = (dilated[0, 0] - eroded[0, 0]) > 0.5
    if not bool(ring.any().item()):
        return None

    diff = np.abs(cand_arr - ref_arr)
    ring_np = ring.numpy()
    return float(diff[ring_np].mean())


@torch.no_grad()
def run_qwen_cacheedit_pair(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt_r1: str,
    prompt_r2: str,
    seed: int = 0,
    cfg_spec: CacheEditConfig,
    resolution_mode: ResolutionMode = "native",
    negative_prompt: str = "",
    steps: int | None = None,
    include_dense_r2: bool = True,
    available_ram_gib_override: float | None = None,
) -> dict[str, Any]:
    """Stream a single multi-round pair: R1 capture -> R2 CacheEdit reuse -> optional dense R2 reference."""
    from .qwen_runtime import TOTAL_STEPS, build_qwen_schedule

    mode_str = str(resolution_mode).strip().lower()
    if mode_str not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")

    hashes = list(image_hashes) if image_hashes is not None else [rgb_sha256(im) for im in images]
    eff_steps = int(steps) if steps is not None else int(getattr(rt, "steps", TOTAL_STEPS))
    cfg_branches = 2 if (float(rt.cfg) > 1.0 and negative_prompt is not None) else 1
    sched = build_qwen_schedule("Native", len(images), steps=eff_steps, branches=cfg_branches)

    orig_ref_sizes = [[int(im.size[0]), int(im.size[1])] for im in images]
    if mode_str == "native":
        nat_w, nat_h = resolve_native_canvas(images, multiple_of=32, max_area=None)
        aligned_ref_sizes = [
            list(align_native_wh(w, h, multiple_of=32, max_area=None)) for w, h in orig_ref_sizes
        ]
        req_h, req_w = int(nat_h), int(nat_w)
        preserve_native = True
    else:
        res_px = int(mode_str)
        aligned_ref_sizes = [[res_px, res_px] for _ in orig_ref_sizes]
        req_h, req_w = res_px, res_px
        preserve_native = False

    # Host-RAM safety guard before R1 capture
    model_blocks = list(getattr(rt.model, "transformer_blocks", []))
    est_n_layers = len(model_blocks)
    vae_scale = int(getattr(getattr(rt, "pipe", None), "vae_scale_factor", 8) or 8)
    model_cfg = getattr(rt.model, "config", None)
    patch_sz = int(getattr(model_cfg, "patch_size", 2) or 2)
    latent_step = max(1, vae_scale * patch_sz)
    est_n_noisy = max(1, req_h // latent_step) * max(1, req_w // latent_step)

    est_hidden_dim = getattr(rt.model, "inner_dim", None)
    if est_hidden_dim is None and model_cfg is not None:
        n_heads = getattr(model_cfg, "num_attention_heads", None)
        head_dim = getattr(model_cfg, "attention_head_dim", None)
        if n_heads is not None and head_dim is not None:
            est_hidden_dim = int(n_heads) * int(head_dim)
    if est_hidden_dim is None and model_blocks:
        est_hidden_dim = int(model_blocks[0].attn.to_q.in_features)
    est_hidden_dim = int(est_hidden_dim or 0)

    avail_ram_gib = (
        float(available_ram_gib_override)
        if available_ram_gib_override is not None
        else _read_available_host_ram_gib()
    )
    budget_gib = (
        min(float(cfg_spec.max_acache_gib), 0.70 * float(avail_ram_gib))
        if avail_ram_gib is not None
        else float(cfg_spec.max_acache_gib)
    )

    def _project_acache_bytes(stride: int) -> int:
        n_cached_steps = len(range(1, eff_steps, int(stride))) if eff_steps > 1 else 0
        n_cached_calls = n_cached_steps * int(cfg_branches)
        return estimate_acache_bytes(
            n_cached_calls,
            est_n_layers,
            est_n_noisy,
            est_hidden_dim,
            dtype_bytes=2,
        )

    eff_stride = int(cfg_spec.capture_step_stride)
    budget_bytes = budget_gib * float(1024**3)
    ram_guard_triggered = False
    while eff_stride < max(1, eff_steps) and _project_acache_bytes(eff_stride) > budget_bytes:
        ram_guard_triggered = True
        eff_stride += 1

    projected_acache_gib = float(_project_acache_bytes(eff_stride)) / float(1024**3)
    eff_cfg = (
        replace(cfg_spec, capture_step_stride=eff_stride)
        if eff_stride != int(cfg_spec.capture_step_stride)
        else cfg_spec
    )

    dev = rt.pipe._execution_device
    cache = CacheEditRoundCache(storage=eff_cfg.acache_storage)
    r1_img: Image.Image | None = None
    r2_img: Image.Image | None = None
    r2_dense_img: Image.Image | None = None
    r1_stats: dict[str, Any] = {}
    r2_stats: dict[str, Any] = {}
    r2_dense_stats: dict[str, Any] = {}
    cap_summary: dict[str, Any] = {}
    ce_sum: dict[str, Any] = {}
    ed_ids_cpu: torch.Tensor | None = None
    grid_hw: tuple[int, int] | None = None
    r1_wall_s = 0.0
    r2_wall_s = 0.0
    r2_dense_wall_s = 0.0

    try:
        t_r1_0 = time.perf_counter()
        with install_qwen_cacheedit(
            rt.model,
            mode="capture",
            cache=cache,
            cfg=eff_cfg,
            num_steps=eff_steps,
            cfg_branches=cfg_branches,
        ) as cap_state:
            r1_img, _, r1_stats = rt.generate(
                images,
                prompt_r1,
                image_hashes=hashes,
                schedule=sched,
                seed=seed,
                negative_prompt=negative_prompt,
                use_c1_cache=False,
                use_c2_vit_cache=False,
                uninstrumented=True,
                height=req_h,
                width=req_w,
                preserve_native_ref_res=preserve_native,
            )
            cap_summary = cap_state.summary(cache)
        r1_wall_s = float(time.perf_counter() - t_r1_0)

        t_r2_0 = time.perf_counter()
        with install_qwen_cacheedit(
            rt.model,
            mode="reuse",
            cache=cache,
            cfg=eff_cfg,
            num_steps=eff_steps,
            cfg_branches=cfg_branches,
        ) as reuse_state:
            r2_img, _, r2_stats = rt.generate(
                images,
                prompt_r2,
                image_hashes=hashes,
                schedule=sched,
                seed=seed,
                negative_prompt=negative_prompt,
                use_c1_cache=False,
                use_c2_vit_cache=False,
                uninstrumented=True,
                height=req_h,
                width=req_w,
                preserve_native_ref_res=preserve_native,
            )
            ce_sum = reuse_state.summary(cache)
            ed_ids_cpu = reuse_state.editable_ids_cpu
            grid_hw = reuse_state.target_grid_hw
        r2_wall_s = float(time.perf_counter() - t_r2_0)

        # Free R1 activation cache before optional dense R2 reference
        cache.clear()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        if include_dense_r2:
            t_r2d_0 = time.perf_counter()
            r2_dense_img, _, r2_dense_stats = rt.generate(
                images,
                prompt_r2,
                image_hashes=hashes,
                schedule=sched,
                seed=seed,
                negative_prompt=negative_prompt,
                use_c1_cache=False,
                use_c2_vit_cache=False,
                uninstrumented=True,
                height=req_h,
                width=req_w,
                preserve_native_ref_res=preserve_native,
            )
            r2_dense_wall_s = float(time.perf_counter() - t_r2d_0)
    finally:
        cache.clear()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ghosting_l1 = (
        compute_ghosting_boundary_l1(r2_img, r2_dense_img, ed_ids_cpu, grid_hw)
        if include_dense_r2
        else None
    )

    r1_timings = r1_stats.get("timings") or {}
    r2_timings = r2_stats.get("timings") or {}
    r1_capture_s = (
        float(r1_timings["total_request_s"])
        if r1_timings.get("total_request_s") is not None
        else r1_wall_s
    )
    r2_reuse_s = (
        float(r2_timings["total_request_s"])
        if r2_timings.get("total_request_s") is not None
        else r2_wall_s
    )
    r2_dense_s: float | None = None
    if include_dense_r2:
        r2d_timings = (r2_dense_stats.get("timings") or {}) if r2_dense_stats else {}
        r2_dense_s = (
            float(r2d_timings["total_request_s"])
            if r2d_timings.get("total_request_s") is not None
            else r2_dense_wall_s
        )

    r2_e2e_speedup = (
        float(r2_dense_s) / float(r2_reuse_s)
        if (r2_dense_s is not None and r2_reuse_s > 0.0)
        else None
    )
    breakeven_rounds = (
        int(math.ceil(float(r1_capture_s) / float(r2_dense_s - r2_reuse_s)))
        if (r2_dense_s is not None and r2_dense_s > r2_reuse_s)
        else None
    )

    actual_acache_gib = float(int(ce_sum.get("acache_bytes", 0))) / float(1024**3)
    mechanism_valid = bool(cap_summary.get("mechanism_valid", False) and ce_sum.get("mechanism_valid", False))
    cacheedit_stats = {
        "tau": float(cfg_spec.tau),
        "dilation_iters": int(cfg_spec.dilation_iters),
        "use_bbox_alignment": bool(cfg_spec.use_bbox_alignment),
        "full_fallback_ratio": float(cfg_spec.full_fallback_ratio),
        "acache_storage": cfg_spec.acache_storage,
        "capture_step_stride": int(cfg_spec.capture_step_stride),
        "max_acache_gib": float(cfg_spec.max_acache_gib),
        "acache_ram_guard_triggered": bool(ram_guard_triggered),
        "effective_capture_step_stride": int(eff_stride),
        "projected_acache_gib": float(projected_acache_gib),
        "actual_acache_gib": float(actual_acache_gib),
        "host_mem_avail_gib": float(avail_ram_gib) if avail_ram_gib is not None else None,
        "raw_editable_ratio": ce_sum.get("raw_editable_ratio"),
        "final_editable_ratio": ce_sum.get("final_editable_ratio"),
        "static_replay_ratio": ce_sum.get("static_replay_ratio"),
        "mean_cos_sim": ce_sum.get("mean_cos_sim"),
        "min_cos_sim": ce_sum.get("min_cos_sim"),
        "bbox_xyxy": ce_sum.get("bbox_xyxy"),
        "fallback_to_dense": bool(ce_sum.get("fallback_to_dense", False)),
        "acache_bytes": int(ce_sum.get("acache_bytes", 0)),
        "acache_is_pinned_all": bool(ce_sum.get("acache_is_pinned_all", False)),
        "acache_h2d_s": float(ce_sum.get("acache_h2d_s", 0.0)),
        "ghosting_boundary_l1": ghosting_l1,
        "mechanism_valid": mechanism_valid,
        "n_noisy": ce_sum.get("n_noisy"),
        "n_ref": int(ce_sum.get("n_ref", 0)),
        "n_dyn": int(ce_sum.get("n_dyn", 0)),
        "n_stat": int(ce_sum.get("n_stat", 0)),
        "target_grid_hw": ce_sum.get("target_grid_hw"),
        "r1_captured_calls": int(cap_summary.get("captured_calls", 0)),
        "dense_calls": int(ce_sum.get("dense_calls", 0)),
        "sparse_calls": int(ce_sum.get("sparse_calls", 0)),
        "sparse_blocks_executed": int(ce_sum.get("sparse_blocks_executed", 0)),
        "r1_capture_s": float(r1_capture_s),
        "r2_e2e_speedup": r2_e2e_speedup,
        "breakeven_rounds": breakeven_rounds,
    }

    action_audit = {
        "n_fresh_steps": int(len(reuse_state.dense_steps)) if "reuse_state" in locals() else 0,
        "n_sparse_steps": int(len(reuse_state.sparse_steps)) if "reuse_state" in locals() else 0,
        "n_fresh_calls": int(ce_sum.get("dense_calls", 0)),
        "n_sparse_calls": int(ce_sum.get("sparse_calls", 0)),
        "sparse_blocks_executed": int(ce_sum.get("sparse_blocks_executed", 0)),
        "fallback_to_dense": bool(ce_sum.get("fallback_to_dense", False)),
        "n_dyn": int(ce_sum.get("n_dyn", 0)),
        "n_stat": int(ce_sum.get("n_stat", 0)),
        "n_noisy": ce_sum.get("n_noisy"),
        "n_ref": int(ce_sum.get("n_ref", 0)),
    }

    timings = dict(r2_timings)
    timings["r1_denoise_s"] = float(r1_timings.get("denoise_s", 0.0))
    timings["r1_total_request_s"] = float(r1_timings.get("total_request_s", 0.0))
    timings["r1_capture_s"] = float(r1_capture_s)
    timings["acache_h2d_s"] = float(ce_sum.get("acache_h2d_s", 0.0))
    if include_dense_r2 and r2_dense_stats:
        r2d_timings = r2_dense_stats.get("timings") or {}
        timings["r2_dense_denoise_s"] = float(r2d_timings.get("denoise_s", 0.0))
        timings["r2_dense_total_request_s"] = float(r2d_timings.get("total_request_s", 0.0))
    timings["r2_e2e_speedup"] = r2_e2e_speedup
    timings["breakeven_rounds"] = breakeven_rounds

    r2_geom = dict(r2_stats.get("geometry") or {})
    geometry = {
        "resolution_mode": mode_str,
        "target_hw": r2_geom.get("target_hw", [req_h, req_w]),
        "target_grid_hw": ce_sum.get("target_grid_hw"),
        "orig_ref_sizes": orig_ref_sizes,
        "aligned_ref_sizes": aligned_ref_sizes,
        "vae_image_sizes": r2_geom.get("vae_image_sizes", []),
    }

    peak_vram_mib = max(
        float(r1_stats.get("peak_vram_mib", 0.0)),
        float(r2_stats.get("peak_vram_mib", 0.0)),
    )

    return {
        "r1_image": r1_img,
        "r2_image": r2_img,
        "r2_dense_image": r2_dense_img,
        "cacheedit_stats": cacheedit_stats,
        "action_audit": action_audit,
        "theoretical_native_macs": int(ce_sum.get("theoretical_native_macs", 0)),
        "theoretical_method_macs": int(ce_sum.get("theoretical_method_macs", 0)),
        "theoretical_macs_speedup": float(ce_sum.get("theoretical_macs_speedup", 1.0)),
        "timings": timings,
        "geometry": geometry,
        "peak_vram_mib": peak_vram_mib,
    }
