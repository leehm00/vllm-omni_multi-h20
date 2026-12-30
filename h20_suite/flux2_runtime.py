# SPDX-License-Identifier: Apache-2.0
"""Zero-offload FLUX.2-klein-4B runtime: selective Late23 INT8 capture, Triton fused supply, and 2-session contention."""

from __future__ import annotations

import gc
import math
import statistics
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .contract import SCARefPlan
from .env_paths import verify_zero_offload
from .noisy_ffn_skip import WholeSiteNoisyFFNController
from .fused_int8_rope import (
    BoundedPinnedRingBuffer,
    LastReaderSlotPool,
    PreRopeInt8KV,
    copy_int8_kv_to_host_async,
    copy_tensor_to_host_async,
    dequantize_grouped_int8,
    encode_pre_rope_grouped_int8,
    triton_available,
    triton_bf16_rope_k_and_v_scatter,
    triton_int8_dequant_rope_k_and_v_scatter,
    unpack_packed_int8_blob,
)
from .metrics import rgb_sha256
from .online_selector import (
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineDecision,
    apply_structural_guard_to_decision,
    compute_bank_version,
    evaluate_structural_guard,
    resolve_per_ref_aging_params,
)

SupplyMode = Literal["native", "resident", "sync_h2d_bf16", "async_h2d_bf16", "async_h2d_int8"]
PROBE_FLUX2_DRIFT_LAYERS = frozenset((0, 4, 10, 17, 24))
PROBE_FLUX2_ATTN_LAYERS = frozenset((0, 4, 10, 17, 24))


# ---------------------------------------------------------------------------
# Pipeline Loader & C1 Latent Cache
# ---------------------------------------------------------------------------


def load_flux2_pipeline(
    model_path: str,
    device: str = "cuda:0",
    enable_vae_tiling: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load FLUX.2-klein-4B completely resident on GPU VRAM (zero Accelerate offload hooks)."""
    from diffusers import Flux2KleinPipeline

    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.cuda.init()
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    pipe = Flux2KleinPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.to(dev)
    if enable_vae_tiling:
        pipe.vae.enable_tiling()
    torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t0
    offload_check = verify_zero_offload(pipe, components=("vae", "text_encoder", "transformer"))
    static_alloc_mib = float(torch.cuda.memory_allocated(dev) / (1024.0**2))
    return pipe, {
        "model_path": str(model_path),
        "device": str(dev),
        "load_s": load_s,
        "static_alloc_mib": static_alloc_mib,
        "vae_tiling": enable_vae_tiling,
        **offload_check,
    }


@dataclass
class C1LatentEntry:
    ref_sha256: str
    target_h: int
    target_w: int
    packed_latent: torch.Tensor
    latent_h: int
    latent_w: int


class Flux2C1Cache:
    """In-memory C1 VAE packed latent cache keyed by ``(ref_sha256, h, w)``."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, int, int], C1LatentEntry] = {}
        self.hits = 0
        self.misses = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0

    def get(self, ref_sha256: str, target_h: int, target_w: int) -> C1LatentEntry | None:
        entry = self._store.get((str(ref_sha256), int(target_h), int(target_w)))
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, entry: C1LatentEntry) -> None:
        self._store[(entry.ref_sha256, int(entry.target_h), int(entry.target_w))] = entry

    def stats(self) -> dict[str, Any]:
        tot = self.hits + self.misses
        return {"entries": len(self._store), "hits": self.hits, "misses": self.misses, "hit_rate": self.hits / tot if tot else 0.0}


# ---------------------------------------------------------------------------
# Selective Pre-RoPE Step Bank (BF16 or Grouped-INT8, Pinned Async D2H)
# ---------------------------------------------------------------------------


@dataclass
class Flux2PreRopeStepBank:
    """Pre-RoPE KV bank keyed by ``(step_idx, layer_idx, ref_k)`` storing [1, seq, H, D] BF16 or INT8."""

    payload_dtype: Literal["bf16", "int8"] = "int8"
    group_size: int = 32
    pin_memory: bool = True
    packed_int8: bool = False
    keep_on_device: bool = False
    capture_steps: tuple[int, ...] = ()
    entries: dict[tuple[int, int, int], Any] = field(default_factory=dict)
    ref_sha_by_k: dict[int, str] = field(default_factory=dict)
    ref_tokens_by_k: dict[int, int] = field(default_factory=dict)
    source_ref_hashes: tuple[str, ...] = ()
    bank_version: str = ""
    encode_seconds: float = 0.0
    d2h_seconds: float = 0.0
    d2h_bytes: int = 0

    def put_from_device(
        self,
        step_idx: int,
        layer_idx: int,
        ref_k: int,
        k_pre: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        copy_stream: Any = None,
    ) -> None:
        key = (int(step_idx), int(layer_idx), int(ref_k))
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
    ) -> Flux2PreRopeStepBank:
        if self.payload_dtype == "int8" and (not packed or all(getattr(v, "is_packed", False) for v in self.entries.values())):
            if bool(pin_memory) == bool(self.pin_memory):
                return self
        use_pin = bool(pin_memory and torch.cuda.is_available())
        out = Flux2PreRopeStepBank(
            payload_dtype="int8",
            group_size=group_size,
            pin_memory=use_pin,
            packed_int8=bool(packed),
            keep_on_device=False,
            capture_steps=self.capture_steps,
            ref_sha_by_k=dict(self.ref_sha_by_k),
            ref_tokens_by_k=dict(self.ref_tokens_by_k),
            source_ref_hashes=tuple(self.source_ref_hashes),
            bank_version=self.bank_version,
        )
        t0 = time.perf_counter()
        for key, val in self.entries.items():
            if isinstance(val, PreRopeInt8KV):
                if packed:
                    pkt = val.pack_contiguous(pin_memory=use_pin)
                elif use_pin:
                    pkt = val.pin_memory()
                else:
                    pkt = PreRopeInt8KV(
                        k_int8=val.k_int8.detach().cpu().contiguous(),
                        k_scale=val.k_scale.detach().cpu().contiguous(),
                        v_int8=val.v_int8.detach().cpu().contiguous(),
                        v_scale=val.v_scale.detach().cpu().contiguous(),
                        layout=val.layout,
                        group_size=val.group_size,
                        scale_dtype=val.scale_dtype,
                        shape=val.shape,
                    )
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

    def extract_ref_bundle(self, ref_k: int, *, steps: tuple[int, ...] | None = None) -> dict[str, Any]:
        """Extract ``{"steps": {step_idx: {layer_idx: payload}}}`` for a single reference object."""
        step_filter = set(int(s) for s in steps) if steps is not None else None
        per_step: dict[int, dict[int, Any]] = {}
        nbytes = 0
        for (s_idx, l_idx, rk), val in self.entries.items():
            if rk != int(ref_k):
                continue
            if step_filter is not None and s_idx not in step_filter:
                continue
            per_step.setdefault(s_idx, {})[l_idx] = val
            nbytes += estimate_payload_nbytes(val)
        return {
            "steps": per_step,
            "nbytes": nbytes,
            "meta": {
                "ref_sha256": self.ref_sha_by_k.get(int(ref_k), ""),
                "n_tokens": self.ref_tokens_by_k.get(int(ref_k), 0),
                "payload_dtype": self.payload_dtype,
            },
        }

    def merge_ref_bundle(self, ref_k: int, bundle: dict[str, Any]) -> None:
        steps_dict = bundle.get("steps", {})
        for s_idx, layer_dict in steps_dict.items():
            for l_idx, val in layer_dict.items():
                self.entries[(int(s_idx), int(l_idx), int(ref_k))] = val

    @property
    def nbytes(self) -> int:
        total = 0
        for val in self.entries.values():
            total += estimate_payload_nbytes(val)
        return total

    def clear(self) -> None:
        self.entries.clear()


# ---------------------------------------------------------------------------
# Helpers: Attention Mass, Drift, MACs
# ---------------------------------------------------------------------------


def _measure_flux2_noisy_to_ref_attn_mass(
    noisy_q: torch.Tensor,
    key_full: torch.Tensor,
    ref_slices_in_key: dict[int, tuple[int, int]],
    *,
    return_per_token: bool = False,
) -> tuple[dict[int, float], dict[int, list[float]]]:
    """Compute exact chunked softmax attention mass (and optional per-token scores) onto each ref KV slice."""
    if not ref_slices_in_key:
        return {}, {}
    q = noisy_q[0].transpose(0, 1).float()  # [H, n_out, D]
    k_t = key_full[0].permute(1, 2, 0).float()  # [H, D, S_k]
    n_heads, n_out, head_dim = q.shape
    scale = 1.0 / math.sqrt(float(head_dim))
    ref_sums: dict[int, float] = {rk: 0.0 for rk in ref_slices_in_key}
    tok_sums: dict[int, torch.Tensor] = (
        {rk: torch.zeros(max(0, re - rs), device=q.device, dtype=torch.float32) for rk, (rs, re) in ref_slices_in_key.items()}
        if return_per_token
        else {}
    )
    chunk = 128
    for s0 in range(0, n_out, chunk):
        q_c = q[:, s0 : s0 + chunk, :]
        probs = torch.softmax(torch.bmm(q_c, k_t) * scale, dim=-1)
        for rk, (rs, re) in ref_slices_in_key.items():
            if re > rs:
                sl = probs[:, :, rs:re]
                ref_sums[rk] += float(sl.sum().item())
                if return_per_token:
                    tok_sums[rk] += sl.sum(dim=(0, 1))
    denom = float(n_heads * max(1, n_out))
    masses = {rk: val / denom for rk, val in ref_sums.items()}
    per_tok = {rk: (vec / denom).detach().cpu().tolist() for rk, vec in tok_sums.items()} if return_per_token else {}
    return masses, per_tok


def _compute_flux2_kv_drift(k_pre: torch.Tensor, v_raw: torch.Tensor, ref_entry: Any) -> dict[str, float]:
    if isinstance(ref_entry, PreRopeInt8KV):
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


def estimate_flux2_macs(
    transformer: Any,
    *,
    n_txt: int,
    n_out: int,
    ref_tokens: list[int],
    step_active_refs: list[tuple[int, ...]],
    step_kv_refs: list[tuple[int, ...]],
    reused_by_step_layer: dict[tuple[int, int], list[int]] | None = None,
) -> tuple[int, int]:
    """Analytic whole-denoising MAC comparison (native vs method) across dual + single blocks."""
    hidden = int(getattr(transformer.config, "joint_attention_dim", 3072))
    heads = int(getattr(transformer.config, "num_attention_heads", 24))
    head_dim = int(getattr(transformer.config, "attention_head_dim", 128))
    inner = heads * head_dim
    num_dual = len(transformer.transformer_blocks)
    num_single = len(transformer.single_transformer_blocks)
    mlp_ratio = float(getattr(transformer.config, "mlp_ratio", 3.0))
    mlp_hidden_dim = int(round(inner * mlp_ratio))

    full_img = n_out + sum(ref_tokens)
    native_total = 0
    method_total = 0

    def _layer_cost(is_dual: bool, active_img: int, kv_img: int) -> int:
        seq_q = n_txt + active_img
        seq_k = n_txt + kv_img
        if is_dual:
            qkv_proj = 3 * (active_img + n_txt) * inner * inner + (active_img + n_txt) * inner * inner
            ffn = (active_img + n_txt) * (inner * (2 * mlp_hidden_dim) + mlp_hidden_dim * inner)
        else:
            qkv_proj = 3 * seq_q * inner * inner + seq_q * inner * inner
            ffn = seq_q * (inner * (2 * mlp_hidden_dim) + mlp_hidden_dim * inner)
        attn_m = 2 * seq_q * seq_k * heads * head_dim
        return int(qkv_proj + ffn + attn_m)

    total_layers = num_dual + num_single
    for s_idx, (active_rk, kv_rk) in enumerate(zip(step_active_refs, step_kv_refs)):
        full_kv_img = full_img
        for l_idx in range(total_layers):
            is_dual = l_idx < num_dual
            native_total += _layer_cost(is_dual, full_img, full_kv_img)
            reused_l = set(reused_by_step_layer.get((s_idx, l_idx), [])) if reused_by_step_layer else set()
            fresh_l = [k for k in kv_rk if k not in reused_l]
            active_l = n_out + sum(ref_tokens[k] for k in fresh_l)
            kv_l = n_out + sum(ref_tokens[k] for k in kv_rk)
            method_total += _layer_cost(is_dual, active_l, kv_l)
    return int(native_total), int(method_total)


# ---------------------------------------------------------------------------
# Pre-RoPE Capture & Triton Fused Reuse Processors for FLUX.2-klein-4B
# ---------------------------------------------------------------------------


@dataclass
class StepExecutionContext:
    step_idx: int
    n_txt: int
    n_out: int
    ref_tokens: list[int]
    active_refs: list[int]
    active_ref_slices: dict[int, tuple[int, int]]  # ref_k -> (start_in_img, end_in_img)
    capture_refs: set[int]
    retired_refs: set[int]
    reused_refs_by_layer: dict[int, list[int]]
    within_capture_refs: set[int]
    within_kv_by_ref: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]
    cross_bank: Flux2PreRopeStepBank | None
    capture_bank: Flux2PreRopeStepBank | None
    capture_stream: Any
    supply_mode: SupplyMode
    ref_rotary_native: dict[int, tuple[torch.Tensor, torch.Tensor]]
    ref_rotary_f32: dict[int, tuple[torch.Tensor, torch.Tensor]]
    token_masks: dict[int, torch.Tensor | None]
    resident_gpu_bank: dict[tuple[int, int, int], Any]
    ring_buf: BoundedPinnedRingBuffer | None
    slot_pool: LastReaderSlotPool | None
    use_triton: bool
    total_layers: int
    plans: dict[int, SCARefPlan]
    drift_reference_bank: Flux2PreRopeStepBank | None = None
    collect_drift: bool = False
    measure_noisy_to_ref_attn: bool = False
    measure_per_token_attn: bool = False
    capture_sketch_bank: GpuSketchBank | None = None
    online_observer: GpuOnlineDriftObserver | None = None
    num_dual: int = 5
    num_single: int = 20
    sigma: float = 0.0
    noisy_skip_mode: str = "whole_block_when_no_active_refs"
    noisy_skip_blocks: tuple[int, ...] = ()
    noisy_reuse_steps: tuple[int, ...] = ()
    record_noisy_delta_step: int | None = None
    noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None
    noisy_ffn_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    within_anchor_step_by_ref: dict[int, int] = field(default_factory=dict)
    actual_within_anchor_captures_set: set[tuple[int, int, int]] = field(default_factory=set)
    actual_within_origins_read: set[int] = field(default_factory=set)
    actual_cross_origins_read: set[int] = field(default_factory=set)
    executed_ffn_skips: int = 0
    skipped_block_indices: set[int] = field(default_factory=set)
    omitted_single_ffn_macs: int = 0
    h2d_bytes: int = 0
    h2d_sync_wait_s: float = 0.0
    drift_records: list[dict[str, Any]] = field(default_factory=list)
    attn_mass_records: list[dict[str, Any]] = field(default_factory=list)


def _resolve_flux2_ref_source(ctx: StepExecutionContext, rk: int, layer_idx: int) -> tuple[str, int]:
    plan = ctx.plans[rk]
    if ctx.step_idx in plan.within_reuse_steps and rk in ctx.within_kv_by_ref:
        anc_w = ctx.within_anchor_step_by_ref.get(rk)
        if anc_w is None:
            anc_w = int(plan.anchor_step) if plan.anchor_step is not None else max(0, ctx.step_idx - 1)
        return "within", int(anc_w)
    if plan.source_round is not None and plan.anchor_step is not None:
        return "cross", int(plan.anchor_step)
    if plan.anchor_step is not None and rk not in ctx.within_kv_by_ref:
        return "cross", int(plan.anchor_step)
    if ctx.cross_bank is not None and plan.reuse_steps:
        src_s = int(plan.anchor_step) if plan.anchor_step is not None else int(ctx.step_idx)
        if (src_s, layer_idx, rk) in ctx.cross_bank.entries:
            return "cross", src_s
    return "within", int(plan.anchor_step) if plan.anchor_step is not None else 0


def _layer_uses_pool_triton_flux2(ctx: StepExecutionContext, layer_idx: int, reused_refs: list[int]) -> bool:
    if not reused_refs or ctx.slot_pool is None:
        return False
    if ctx.supply_mode not in ("async_h2d_int8", "async_h2d_bf16", "resident"):
        return False
    return all(_resolve_flux2_ref_source(ctx, rk, layer_idx)[0] == "cross" and ctx.token_masks.get(rk) is None for rk in reused_refs)


def _assemble_and_attend_flux2(
    *,
    ctx: StepExecutionContext,
    layer_idx: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    txt_len: int,
    noisy_q: torch.Tensor,
    attention_mask: torch.Tensor | None,
    backend: Any,
    parallel_config: Any,
) -> torch.Tensor:
    """Splice cached Pre-RoPE K/V (via Triton+LastReaderPool or PyTorch ref), omitting duplicates & retired refs."""
    from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb, dispatch_attention_fn

    reused_refs = ctx.reused_refs_by_layer.get(layer_idx, [])
    reused_set = set(reused_refs)
    need_probe = ctx.measure_noisy_to_ref_attn and layer_idx in PROBE_FLUX2_ATTN_LAYERS

    # Determine which active refs in `key`/`value` are genuinely fresh in THIS layer (not reused or retired).
    # `key` has layout [text (txt_len), noisy (n_out), active_ref_0, active_ref_1, ...]
    keep_segments: list[tuple[int, int]] = [(0, txt_len + ctx.n_out)]
    fresh_active_order: list[int] = []
    for k in ctx.active_refs:
        if k in ctx.retired_refs or k in reused_set:
            continue
        s, e = ctx.active_ref_slices[k]
        keep_segments.append((txt_len + s, txt_len + e))
        fresh_active_order.append(k)

    # Collapse contiguous kept segments for zero-overhead slicing
    merged_segments: list[tuple[int, int]] = []
    for ks, ke in keep_segments:
        if merged_segments and merged_segments[-1][1] == ks:
            merged_segments[-1] = (merged_segments[-1][0], ke)
        else:
            merged_segments.append((ks, ke))

    if len(merged_segments) == 1 and merged_segments[0] == (0, key.shape[1]):
        k_base = key
        v_base = value
    elif len(merged_segments) == 1:
        s0, e0 = merged_segments[0]
        k_base = key[:, s0:e0]
        v_base = value[:, s0:e0]
    else:
        k_base = torch.cat([key[:, s0:e0] for s0, e0 in merged_segments], dim=1)
        v_base = torch.cat([value[:, s0:e0] for s0, e0 in merged_segments], dim=1)

    base_len = int(k_base.shape[1])

    def _source_step_for(rk: int) -> tuple[str, int]:
        return _resolve_flux2_ref_source(ctx, rk, layer_idx)

    use_pool_triton = _layer_uses_pool_triton_flux2(ctx, layer_idx, reused_refs)

    if use_pool_triton:
        assert ctx.slot_pool is not None
        next_l = layer_idx + 1
        if ctx.ring_buf is not None and ctx.cross_bank is not None and next_l < ctx.total_layers:
            next_refs = ctx.reused_refs_by_layer.get(next_l, [])
            if _layer_uses_pool_triton_flux2(ctx, next_l, next_refs):
                for rk in next_refs:
                    src_kind, src_step = _resolve_flux2_ref_source(ctx, rk, next_l)
                    if src_kind == "cross":
                        pkey = (src_step, next_l, rk)
                        if pkey in ctx.cross_bank.entries:
                            ctx.ring_buf.prefetch(pkey, ctx.cross_bank.entries[pkey])

        slot_id = ctx.slot_pool.acquire((ctx.step_idx, layer_idx), reader_count=1)
        try:
            k_buf, v_buf = ctx.slot_pool.get_buffers(slot_id)
            k_buf[:, :base_len].copy_(k_base)
            v_buf[:, :base_len].copy_(v_base)

            dst = base_len
            ref_slices_in_key: dict[int, tuple[int, int]] = {}
            pos = txt_len + ctx.n_out
            for fk in fresh_active_order:
                flen = ctx.ref_tokens[fk]
                ref_slices_in_key[fk] = (pos, pos + flen)
                pos += flen

            for rk in reused_refs:
                _, src_step = _source_step_for(rk)
                ctx.actual_cross_origins_read.add(int(src_step))
                pkey = (src_step, layer_idx, rk)
                if ctx.supply_mode == "resident":
                    dev_payload = ctx.resident_gpu_bank[pkey]
                else:
                    assert ctx.ring_buf is not None and ctx.cross_bank is not None
                    wt0 = time.perf_counter()
                    _, dev_payload = ctx.ring_buf.wait_ready(pkey, fallback_payload=ctx.cross_bank.entries[pkey])
                    ctx.h2d_sync_wait_s += time.perf_counter() - wt0

                cos_r, sin_r = ctx.ref_rotary_f32[rk]
                tok_len = ctx.ref_tokens[rk]
                if isinstance(dev_payload, PreRopeInt8KV):
                    triton_int8_dequant_rope_k_and_v_scatter(
                        dev_payload.k_int8,
                        dev_payload.k_scale,
                        dev_payload.v_int8,
                        dev_payload.v_scale,
                        cos_r,
                        sin_r,
                        k_buf,
                        v_buf,
                        layout="qwen",
                        group_size=dev_payload.group_size,
                        dst_offset=dst,
                        rope_offset=0,
                        use_triton=ctx.use_triton,
                    )
                else:
                    dk, dv = dev_payload
                    triton_bf16_rope_k_and_v_scatter(
                        dk,
                        dv,
                        cos_r,
                        sin_r,
                        k_buf,
                        v_buf,
                        layout="qwen",
                        dst_offset=dst,
                        rope_offset=0,
                        use_triton=ctx.use_triton,
                    )
                if ctx.ring_buf is not None and ctx.supply_mode != "resident":
                    ctx.ring_buf.release(pkey)
                ref_slices_in_key[rk] = (dst, dst + tok_len)
                dst += tok_len

            k_view = k_buf[:, :dst]
            v_view = v_buf[:, :dst]
            if need_probe:
                masses, per_tok = _measure_flux2_noisy_to_ref_attn_mass(
                    noisy_q, k_view, ref_slices_in_key, return_per_token=ctx.measure_per_token_attn
                )
                rec = {"step": ctx.step_idx, "layer": layer_idx, "masses": masses}
                if per_tok:
                    rec["token_scores"] = per_tok
                ctx.attn_mass_records.append(rec)
            return dispatch_attention_fn(
                query,
                k_view,
                v_view,
                attn_mask=attention_mask,
                backend=backend,
                parallel_config=parallel_config,
            )
        finally:
            ctx.slot_pool.release_reader(slot_id)

    # Non-pool path (Native full-fresh, Within-step0, Sync H2D BF16, or Token-masked)
    extra_k = [k_base]
    extra_v = [v_base]
    ref_slices_in_key = {}
    pos = txt_len + ctx.n_out
    for fk in fresh_active_order:
        flen = ctx.ref_tokens[fk]
        ref_slices_in_key[fk] = (pos, pos + flen)
        pos += flen

    for rk in reused_refs:
        src_kind, src_step = _source_step_for(rk)
        if src_kind == "within":
            ctx.actual_within_origins_read.add(int(src_step))
        else:
            ctx.actual_cross_origins_read.add(int(src_step))
        rot_native = ctx.ref_rotary_native[rk]
        if src_kind == "within":
            k_pre, v_raw = ctx.within_kv_by_ref[rk][layer_idx]
            k_pre = k_pre.to(device=key.device, dtype=key.dtype)
            v_raw = v_raw.to(device=value.device, dtype=value.dtype)
        else:
            rkey = (src_step, layer_idx, rk)
            if rkey in ctx.resident_gpu_bank:
                entry = ctx.resident_gpu_bank[rkey]
                is_host = False
            else:
                assert ctx.cross_bank is not None
                entry = ctx.cross_bank.entries[rkey]
                is_host = True

            if isinstance(entry, PreRopeInt8KV):
                if is_host and entry.k_int8.device != key.device:
                    tw0 = time.perf_counter()
                    entry = entry.to(key.device, non_blocking=False)
                    if key.device.type == "cuda":
                        torch.cuda.synchronize(key.device)
                    ctx.h2d_sync_wait_s += time.perf_counter() - tw0
                    ctx.h2d_bytes += entry.compressed_bytes
                k_pre = dequantize_grouped_int8(entry.k_int8, entry.k_scale, out_dtype=key.dtype)
                v_raw = dequantize_grouped_int8(entry.v_int8, entry.v_scale, out_dtype=value.dtype)
            else:
                k_src, v_src = entry
                if is_host and k_src.device != key.device:
                    tw0 = time.perf_counter()
                    k_pre = k_src.to(device=key.device, dtype=key.dtype, non_blocking=False)
                    v_raw = v_src.to(device=value.device, dtype=value.dtype, non_blocking=False)
                    if key.device.type == "cuda":
                        torch.cuda.synchronize(key.device)
                    ctx.h2d_sync_wait_s += time.perf_counter() - tw0
                    ctx.h2d_bytes += int(k_src.numel() * 2 + v_src.numel() * 2)
                else:
                    k_pre = k_src.to(device=key.device, dtype=key.dtype)
                    v_raw = v_src.to(device=value.device, dtype=value.dtype)

        mask = ctx.token_masks.get(rk)
        if mask is not None:
            k_pre = k_pre[:, mask]
            v_raw = v_raw[:, mask]
            rot_use = (rot_native[0][mask], rot_native[1][mask])
        else:
            rot_use = rot_native
        k_post = apply_rotary_emb(k_pre, rot_use, sequence_dim=1)
        seg_len = int(k_post.shape[1])
        ref_slices_in_key[rk] = (pos, pos + seg_len)
        pos += seg_len
        extra_k.append(k_post)
        extra_v.append(v_raw)

    key_cat = torch.cat(extra_k, dim=1) if len(extra_k) > 1 else extra_k[0]
    val_cat = torch.cat(extra_v, dim=1) if len(extra_v) > 1 else extra_v[0]
    if need_probe:
        masses, per_tok = _measure_flux2_noisy_to_ref_attn_mass(
            noisy_q, key_cat, ref_slices_in_key, return_per_token=ctx.measure_per_token_attn
        )
        rec = {"step": ctx.step_idx, "layer": layer_idx, "masses": masses}
        if per_tok:
            rec["token_scores"] = per_tok
        ctx.attn_mass_records.append(rec)
    return dispatch_attention_fn(
        query,
        key_cat,
        val_cat,
        attn_mask=attention_mask,
        backend=backend,
        parallel_config=parallel_config,
    )


class SCADualAttnProcessor:
    """Drop-in Flux2 dual-stream attention processor supporting Pre-RoPE capture, drift, and Triton reuse."""

    def __init__(self, layer_idx: int, orig_processor: Any) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_processor = orig_processor
        self.ctx: StepExecutionContext | None = None
        self._attention_backend = getattr(orig_processor, "_attention_backend", None)
        self._parallel_config = getattr(orig_processor, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb

        ctx = self.ctx
        if ctx is None:
            return self.orig_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)

        reused_refs = ctx.reused_refs_by_layer.get(self.layer_idx, [])
        need_within = bool(ctx.within_capture_refs)
        need_cross = bool(ctx.capture_refs and ctx.capture_bank is not None)
        need_drift = bool(ctx.collect_drift and ctx.drift_reference_bank is not None and self.layer_idx in PROBE_FLUX2_DRIFT_LAYERS)
        need_probe = bool(ctx.measure_noisy_to_ref_attn and self.layer_idx in PROBE_FLUX2_ATTN_LAYERS)
        need_sketch = bool(
            ctx.capture_sketch_bank is not None
            and ctx.step_idx == ctx.capture_sketch_bank.probe_step
            and self.layer_idx in ctx.capture_sketch_bank.probe_layers
        )
        need_online_obs = bool(
            ctx.online_observer is not None
            and ctx.step_idx == ctx.online_observer.probe_step
            and self.layer_idx in ctx.online_observer.probe_layers
        )
        if (
            not reused_refs
            and not ctx.retired_refs
            and not need_within
            and not need_cross
            and not need_drift
            and not need_probe
            and not need_sketch
            and not need_online_obs
        ):
            return self.orig_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)

        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        for ref_k in ctx.active_refs:
            if ref_k not in ctx.active_ref_slices or ref_k in reused_refs:
                continue
            s, e = ctx.active_ref_slices[ref_k]
            kk = key[:, s:e]
            vv = value[:, s:e]
            if need_cross and ref_k in ctx.capture_refs and ctx.capture_bank is not None:
                ctx.capture_bank.put_from_device(
                    ctx.step_idx, self.layer_idx, ref_k, kk, vv, copy_stream=ctx.capture_stream
                )
            if ref_k in ctx.within_capture_refs:
                ctx.within_kv_by_ref.setdefault(ref_k, {})[self.layer_idx] = (kk.detach().clone(), vv.detach().clone())
                ctx.actual_within_anchor_captures_set.add((int(ctx.step_idx), 0, int(ref_k)))
            if need_drift and ctx.drift_reference_bank is not None:
                ref_ent = ctx.drift_reference_bank.entries.get((ctx.step_idx, self.layer_idx, ref_k))
                if ref_ent is not None:
                    ctx.drift_records.append(
                        {"step": ctx.step_idx, "layer": self.layer_idx, "ref_idx": ref_k, **_compute_flux2_kv_drift(kk, vv, ref_ent)}
                    )
            if need_sketch and ctx.capture_sketch_bank is not None:
                ctx.capture_sketch_bank.put_from_device(self.layer_idx, ref_k, kk)
            if need_online_obs and ctx.online_observer is not None:
                ctx.online_observer.observe_layer(self.layer_idx, ref_k, kk)

        txt_len = int(encoder_hidden_states.shape[1]) if encoder_hidden_states is not None else 0
        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (attn.heads, -1)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (attn.heads, -1)))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        noisy_q = query[:, txt_len : txt_len + ctx.n_out]
        out = _assemble_and_attend_flux2(
            ctx=ctx,
            layer_idx=self.layer_idx,
            query=query,
            key=key,
            value=value,
            txt_len=txt_len,
            noisy_q=noisy_q,
            attention_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = out.split_with_sizes([txt_len, out.shape[1] - txt_len], dim=1)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        else:
            hidden_states = out
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class SCASingleAttnProcessor:
    """Drop-in Flux2 single-stream attention processor supporting Pre-RoPE capture, drift, and Triton reuse."""

    def __init__(self, layer_idx: int, orig_processor: Any) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_processor = orig_processor
        self.ctx: StepExecutionContext | None = None
        self._attention_backend = getattr(orig_processor, "_attention_backend", None)
        self._parallel_config = getattr(orig_processor, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb

        ctx = self.ctx
        if ctx is None:
            return self.orig_processor(attn, hidden_states, attention_mask, image_rotary_emb)

        reused_refs = ctx.reused_refs_by_layer.get(self.layer_idx, [])
        idx_s = self.layer_idx - int(ctx.num_dual)
        nctrl = ctx.noisy_ffn_ctrl
        if nctrl is not None:
            ctrl_layer_idx = (
                self.layer_idx
                if (nctrl._layer_group_map and max(nctrl._layer_group_map.keys()) >= int(ctx.num_single))
                else idx_s
            )
            skip_via_nctrl = (
                not nctrl.profiling
                and nctrl.should_skip(ctx.step_idx, 0, ctrl_layer_idx)
                and (not ctx.noisy_skip_blocks or idx_s in ctx.noisy_skip_blocks)
            )
            obs_via_nctrl = bool(nctrl.profiling or nctrl.should_observe(ctx.step_idx, 0, ctrl_layer_idx))
        else:
            ctrl_layer_idx = idx_s
            skip_via_nctrl = False
            obs_via_nctrl = False

        ffn_only_mode = ctx.noisy_skip_mode == "single_ffn_only"
        skip_via_ffn_cache = (
            ffn_only_mode
            and nctrl is None
            and (ctx.step_idx in ctx.noisy_reuse_steps)
            and (idx_s in ctx.noisy_skip_blocks)
            and (idx_s in ctx.noisy_ffn_cache)
        )
        record_via_ffn_cache = (
            ffn_only_mode
            and nctrl is None
            and (ctx.record_noisy_delta_step == ctx.step_idx)
            and (idx_s in ctx.noisy_skip_blocks)
        )
        need_single_ffn_hook = skip_via_nctrl or obs_via_nctrl or skip_via_ffn_cache or record_via_ffn_cache

        need_within = bool(ctx.within_capture_refs)
        need_cross = bool(ctx.capture_refs and ctx.capture_bank is not None)
        need_drift = bool(ctx.collect_drift and ctx.drift_reference_bank is not None and self.layer_idx in PROBE_FLUX2_DRIFT_LAYERS)
        need_probe = bool(ctx.measure_noisy_to_ref_attn and self.layer_idx in PROBE_FLUX2_ATTN_LAYERS)
        need_sketch = bool(
            ctx.capture_sketch_bank is not None
            and ctx.step_idx == ctx.capture_sketch_bank.probe_step
            and self.layer_idx in ctx.capture_sketch_bank.probe_layers
        )
        need_online_obs = bool(
            ctx.online_observer is not None
            and ctx.step_idx == ctx.online_observer.probe_step
            and self.layer_idx in ctx.online_observer.probe_layers
        )
        if (
            not reused_refs
            and not ctx.retired_refs
            and not need_within
            and not need_cross
            and not need_drift
            and not need_probe
            and not need_sketch
            and not need_online_obs
            and not need_single_ffn_hook
        ):
            return self.orig_processor(attn, hidden_states, attention_mask, image_rotary_emb)

        qkv_dim = 3 * int(attn.inner_dim)
        mlp_in_dim = int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)
        mlp_mid_dim = int(attn.mlp_hidden_dim)
        skip_mlp_now = skip_via_nctrl or skip_via_ffn_cache
        if skip_mlp_now:
            w_proj = attn.to_qkv_mlp_proj.weight
            b_proj = attn.to_qkv_mlp_proj.bias
            qkv = F.linear(
                hidden_states,
                w_proj[:qkv_dim],
                b_proj[:qkv_dim] if b_proj is not None else None,
            )
            mlp_hidden_states = None
        else:
            proj = attn.to_qkv_mlp_proj(hidden_states)
            qkv, mlp_hidden_states = torch.split(proj, [qkv_dim, mlp_in_dim], dim=-1)
        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        for ref_k in ctx.active_refs:
            if ref_k not in ctx.active_ref_slices or ref_k in reused_refs:
                continue
            s, e = ctx.active_ref_slices[ref_k]
            kk = key[:, ctx.n_txt + s : ctx.n_txt + e]
            vv = value[:, ctx.n_txt + s : ctx.n_txt + e]
            if need_cross and ref_k in ctx.capture_refs and ctx.capture_bank is not None:
                ctx.capture_bank.put_from_device(
                    ctx.step_idx, self.layer_idx, ref_k, kk, vv, copy_stream=ctx.capture_stream
                )
            if ref_k in ctx.within_capture_refs:
                ctx.within_kv_by_ref.setdefault(ref_k, {})[self.layer_idx] = (kk.detach().clone(), vv.detach().clone())
                ctx.actual_within_anchor_captures_set.add((int(ctx.step_idx), 0, int(ref_k)))
            if need_drift and ctx.drift_reference_bank is not None:
                ref_ent = ctx.drift_reference_bank.entries.get((ctx.step_idx, self.layer_idx, ref_k))
                if ref_ent is not None:
                    ctx.drift_records.append(
                        {"step": ctx.step_idx, "layer": self.layer_idx, "ref_idx": ref_k, **_compute_flux2_kv_drift(kk, vv, ref_ent)}
                    )
            if need_sketch and ctx.capture_sketch_bank is not None:
                ctx.capture_sketch_bank.put_from_device(self.layer_idx, ref_k, kk)
            if need_online_obs and ctx.online_observer is not None:
                ctx.online_observer.observe_layer(self.layer_idx, ref_k, kk)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        noisy_q = query[:, ctx.n_txt : ctx.n_txt + ctx.n_out]
        attn_out = _assemble_and_attend_flux2(
            ctx=ctx,
            layer_idx=self.layer_idx,
            query=query,
            key=key,
            value=value,
            txt_len=ctx.n_txt,
            noisy_q=noisy_q,
            attention_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        attn_out = attn_out.flatten(2, 3).to(query.dtype)
        if not need_single_ffn_hook:
            assert mlp_hidden_states is not None
            mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
            out = torch.cat([attn_out, mlp_hidden_states], dim=-1)
            return attn.to_out(out)

        w_proj = attn.to_qkv_mlp_proj.weight
        b_proj = attn.to_qkv_mlp_proj.bias
        w_mlp_in = w_proj[qkv_dim:]
        b_mlp_in = b_proj[qkv_dim:] if b_proj is not None else None
        w_out = attn.to_out.weight
        b_out = attn.to_out.bias
        w_attn_out = w_out[:, : int(attn.inner_dim)]
        w_mlp_out = w_out[:, int(attn.inner_dim) :]

        attn_branch = F.linear(attn_out, w_attn_out, b_out)
        n_txt = int(ctx.n_txt)
        n_out = int(ctx.n_out)
        ffn_row_macs = int(attn.query_dim) * int(mlp_in_dim) + int(mlp_mid_dim) * int(attn.out_dim)
        has_active_refs = int(hidden_states.shape[1]) > (n_txt + n_out)

        def _run_mlp_slice(hs_slice: torch.Tensor) -> torch.Tensor:
            if int(hs_slice.shape[1]) <= 0:
                return hs_slice.new_empty((int(hs_slice.shape[0]), 0, int(attn.out_dim)), dtype=attn_branch.dtype)
            act_sl = attn.mlp_act_fn(F.linear(hs_slice, w_mlp_in, b_mlp_in))
            return F.linear(act_sl, w_mlp_out, None).to(dtype=attn_branch.dtype)

        if skip_via_nctrl:
            assert nctrl is not None
            if nctrl.cfg.mode == "full_seq":
                pred_tn = nctrl.reconstruct(
                    0,
                    ctrl_layer_idx,
                    float(ctx.sigma),
                    whole_mlp_bypassed=(not has_active_refs),
                    n_rows=(n_txt + n_out),
                    ffn_row_macs=ffn_row_macs,
                    step_idx=ctx.step_idx,
                ).to(dtype=attn_branch.dtype)
                if not has_active_refs:
                    mlp_branch = pred_tn
                else:
                    ref_mlp = _run_mlp_slice(hidden_states[:, n_txt + n_out :])
                    mlp_branch = torch.cat([pred_tn[:, :n_txt], pred_tn[:, n_txt:], ref_mlp], dim=1)
            else:
                pred_noisy = nctrl.reconstruct(
                    0,
                    ctrl_layer_idx,
                    float(ctx.sigma),
                    whole_mlp_bypassed=False,
                    n_rows=n_out,
                    ffn_row_macs=ffn_row_macs,
                    step_idx=ctx.step_idx,
                ).to(dtype=attn_branch.dtype)
                txt_mlp = _run_mlp_slice(hidden_states[:, :n_txt])
                if has_active_refs:
                    ref_mlp = _run_mlp_slice(hidden_states[:, n_txt + n_out :])
                    mlp_branch = torch.cat([txt_mlp, pred_noisy, ref_mlp], dim=1)
                else:
                    mlp_branch = torch.cat([txt_mlp, pred_noisy], dim=1)
            ctx.executed_ffn_skips += 1
            ctx.skipped_block_indices.add(idx_s)
            return attn_branch + mlp_branch

        if skip_via_ffn_cache:
            pred_noisy = ctx.noisy_ffn_cache[idx_s].to(device=hidden_states.device, dtype=attn_branch.dtype)
            txt_mlp = _run_mlp_slice(hidden_states[:, :n_txt])
            if has_active_refs:
                ref_mlp = _run_mlp_slice(hidden_states[:, n_txt + n_out :])
                mlp_branch = torch.cat([txt_mlp, pred_noisy, ref_mlp], dim=1)
            else:
                mlp_branch = torch.cat([txt_mlp, pred_noisy], dim=1)
            ctx.executed_ffn_skips += 1
            ctx.skipped_block_indices.add(idx_s)
            ctx.omitted_single_ffn_macs += int(n_out) * int(ffn_row_macs)
            return attn_branch + mlp_branch

        assert mlp_hidden_states is not None
        mlp_act = attn.mlp_act_fn(mlp_hidden_states)
        mlp_branch = F.linear(mlp_act, w_mlp_out, None).to(dtype=attn_branch.dtype)
        noisy_mlp_branch = mlp_branch[:, n_txt : n_txt + n_out]
        if obs_via_nctrl and nctrl is not None:
            obs_tensor = (
                torch.cat([mlp_branch[:, :n_txt], noisy_mlp_branch], dim=1)
                if nctrl.cfg.mode == "full_seq"
                else noisy_mlp_branch
            )
            if nctrl.profiling:
                nctrl.profile_observe(ctx.step_idx, 0, ctrl_layer_idx, float(ctx.sigma), obs_tensor)
            elif nctrl.should_observe(ctx.step_idx, 0, ctrl_layer_idx):
                nctrl.record_anchor(0, ctrl_layer_idx, float(ctx.sigma), obs_tensor)
        if record_via_ffn_cache:
            ctx.noisy_ffn_cache[idx_s] = noisy_mlp_branch.detach()
        return attn_branch + mlp_branch


def install_sca_processors(
    transformer: Any,
) -> tuple[list[SCADualAttnProcessor], list[SCASingleAttnProcessor], list[Any], list[Any]]:
    dual_procs: list[SCADualAttnProcessor] = []
    single_procs: list[SCASingleAttnProcessor] = []
    orig_dual: list[Any] = []
    orig_single: list[Any] = []
    num_dual = len(transformer.transformer_blocks)
    for idx, block in enumerate(transformer.transformer_blocks):
        orig = block.attn.processor
        orig_dual.append(orig)
        proc = SCADualAttnProcessor(idx, orig)
        block.attn.processor = proc
        dual_procs.append(proc)
    for idx, block in enumerate(transformer.single_transformer_blocks):
        orig = block.attn.processor
        orig_single.append(orig)
        proc = SCASingleAttnProcessor(num_dual + idx, orig)
        block.attn.processor = proc
        single_procs.append(proc)
    return dual_procs, single_procs, orig_dual, orig_single


def restore_sca_processors(transformer: Any, orig_dual: list[Any], orig_single: list[Any]) -> None:
    for block, orig in zip(transformer.transformer_blocks, orig_dual):
        block.attn.processor = orig
    for block, orig in zip(transformer.single_transformer_blocks, orig_single):
        block.attn.processor = orig


def _run_transformer_step(
    transformer: Any,
    *,
    noisy_latents: torch.Tensor,
    latent_ids: torch.Tensor,
    ref_latents_list: list[torch.Tensor],
    ref_ids_list: list[torch.Tensor],
    ref_rotary_native: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ref_rotary_f32: dict[int, tuple[torch.Tensor, torch.Tensor]],
    prompt_embeds: torch.Tensor,
    text_ids: torch.Tensor,
    timestep: torch.Tensor,
    step_idx: int,
    plans: dict[int, SCARefPlan],
    cross_bank: Flux2PreRopeStepBank | None,
    within_kv_by_ref: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]],
    capture_refs: set[int],
    within_capture_refs: set[int],
    capture_bank: Flux2PreRopeStepBank | None,
    capture_stream: Any,
    supply_mode: SupplyMode,
    resident_gpu_bank: dict[tuple[int, int, int], Any],
    ring_buf: BoundedPinnedRingBuffer | None,
    slot_pool: LastReaderSlotPool | None,
    use_triton: bool,
    dual_procs: list[SCADualAttnProcessor],
    single_procs: list[SCASingleAttnProcessor],
    drift_reference_bank: Flux2PreRopeStepBank | None = None,
    collect_drift: bool = False,
    measure_noisy_to_ref_attn: bool = False,
    measure_per_token_attn: bool = False,
    noisy_skip_blocks: tuple[int, ...] = (),
    noisy_reuse_steps: tuple[int, ...] = (),
    noisy_delta_cache: dict[int, torch.Tensor] | None = None,
    record_noisy_delta_step: int | None = None,
    noisy_skip_mode: Literal["whole_block_when_no_active_refs", "sliced_noisy_delta", "single_ffn_only"] = "whole_block_when_no_active_refs",
    noisy_slice_delta_cache: dict[int, torch.Tensor] | None = None,
    noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
    noisy_ffn_cache: dict[int, torch.Tensor] | None = None,
    within_anchor_step_by_ref: dict[int, int] | None = None,
    capture_sketch_bank: GpuSketchBank | None = None,
    online_observer: GpuOnlineDriftObserver | None = None,
    dbcache_cfg: Any = None,
    dbcache_stats: Any = None,
    dbcache_force_steps: frozenset[int] = frozenset(),
    total_steps: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    num_dual = len(transformer.transformer_blocks)
    num_single = len(transformer.single_transformer_blocks)
    total_layers = num_dual + num_single
    n_out = int(noisy_latents.shape[1])
    n_txt = int(prompt_embeds.shape[1])
    num_refs = len(ref_latents_list)
    ref_tokens = [int(r.shape[1]) for r in ref_latents_list]

    retired_refs: set[int] = set()
    active_refs: list[int] = []
    reused_refs_by_layer: dict[int, list[int]] = {l: [] for l in range(total_layers)}

    def _has_source(rk: int) -> bool:
        if rk in within_kv_by_ref:
            return True
        if cross_bank is not None:
            anc = plans[rk].anchor_step if plans[rk].anchor_step is not None else step_idx
            return (int(anc), 0, rk) in cross_bank.entries
        return False

    for k in range(num_refs):
        plan = plans[k]
        if plan.retire_step is not None and step_idx >= int(plan.retire_step):
            retired_refs.add(k)
            continue
        reuse_layers = [l for l in range(total_layers) if plan.should_reuse(step_idx, l) and _has_source(k)]
        if len(reuse_layers) == total_layers:
            for l in range(total_layers):
                reused_refs_by_layer[l].append(k)
        else:
            active_refs.append(k)
            for l in reuse_layers:
                reused_refs_by_layer[l].append(k)

    img_parts = [noisy_latents]
    id_parts = [latent_ids[0] if latent_ids.ndim == 3 else latent_ids]
    active_ref_slices: dict[int, tuple[int, int]] = {}
    cur = n_out
    for k in active_refs:
        rl = ref_latents_list[k]
        img_parts.append(rl)
        rid = ref_ids_list[k]
        id_parts.append(rid[0] if rid.ndim == 3 else rid)
        active_ref_slices[k] = (cur, cur + int(rl.shape[1]))
        cur += int(rl.shape[1])

    hidden_states = torch.cat(img_parts, dim=1).to(transformer.dtype)
    active_img_ids = torch.cat(id_parts, dim=0)
    txt_ids_2d = text_ids[0] if text_ids.ndim == 3 else text_ids

    token_masks: dict[int, torch.Tensor | None] = {}
    for k, plan in plans.items():
        if plan.token_mask is None:
            token_masks[k] = None
        elif isinstance(plan.token_mask, torch.Tensor):
            token_masks[k] = plan.token_mask.detach().to(dtype=torch.bool, device=hidden_states.device)
        else:
            token_masks[k] = torch.tensor(plan.token_mask, dtype=torch.bool, device=hidden_states.device)

    ctx = StepExecutionContext(
        step_idx=step_idx,
        n_txt=n_txt,
        n_out=n_out,
        ref_tokens=ref_tokens,
        active_refs=active_refs,
        active_ref_slices=active_ref_slices,
        capture_refs=capture_refs,
        retired_refs=retired_refs,
        reused_refs_by_layer=reused_refs_by_layer,
        within_capture_refs=within_capture_refs,
        within_kv_by_ref=within_kv_by_ref,
        cross_bank=cross_bank,
        capture_bank=capture_bank,
        capture_stream=capture_stream,
        supply_mode=supply_mode,
        ref_rotary_native=ref_rotary_native,
        ref_rotary_f32=ref_rotary_f32,
        token_masks=token_masks,
        resident_gpu_bank=resident_gpu_bank,
        ring_buf=ring_buf,
        slot_pool=slot_pool,
        use_triton=use_triton,
        total_layers=total_layers,
        plans=plans,
        drift_reference_bank=drift_reference_bank,
        collect_drift=collect_drift,
        measure_noisy_to_ref_attn=measure_noisy_to_ref_attn,
        measure_per_token_attn=measure_per_token_attn,
        capture_sketch_bank=capture_sketch_bank,
        online_observer=online_observer,
        num_dual=num_dual,
        num_single=num_single,
        sigma=float(timestep.flatten()[0].item()),
        noisy_skip_mode=str(noisy_skip_mode),
        noisy_skip_blocks=tuple(int(x) for x in noisy_skip_blocks),
        noisy_reuse_steps=tuple(int(x) for x in noisy_reuse_steps),
        record_noisy_delta_step=record_noisy_delta_step,
        noisy_ffn_ctrl=noisy_ffn_ctrl,
        noisy_ffn_cache=(noisy_ffn_cache if noisy_ffn_cache is not None else {}),
        within_anchor_step_by_ref=(within_anchor_step_by_ref if within_anchor_step_by_ref is not None else {}),
    )
    # Kick off async H2D prefetch for layer 0 only when layer 0 actually uses pool+triton
    layer0_refs = reused_refs_by_layer.get(0, [])
    if ring_buf is not None and cross_bank is not None and _layer_uses_pool_triton_flux2(ctx, 0, layer0_refs):
        for rk in layer0_refs:
            src_kind, src_step = _resolve_flux2_ref_source(ctx, rk, 0)
            if src_kind == "cross":
                pkey = (src_step, 0, rk)
                if pkey in cross_bank.entries:
                    ring_buf.prefetch(pkey, cross_bank.entries[pkey])
    for p in dual_procs:
        p.ctx = ctx
    for p in single_procs:
        p.ctx = ctx

    try:
        ts = timestep.to(hidden_states.dtype) * 1000
        temb = transformer.time_guidance_embed(ts, None)
        double_stream_mod_img = transformer.double_stream_modulation_img(temb)
        double_stream_mod_txt = transformer.double_stream_modulation_txt(temb)
        single_stream_mod = transformer.single_stream_modulation(temb)

        hidden_states = transformer.x_embedder(hidden_states)
        encoder_hidden_states = transformer.context_embedder(prompt_embeds)

        image_rotary_emb = transformer.pos_embed(active_img_ids)
        text_rotary_emb = transformer.pos_embed(txt_ids_2d)
        concat_rotary_emb = (
            torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
            torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
        )

        executed_block_skips = 0
        executed_sliced_delta_skips = 0
        quality_sim_sliced_delta_count = 0
        active_refs_blocked_skips = 0
        omitted_single_block_macs = 0

        def _single_block_macs() -> int:
            heads_m = int(getattr(transformer.config, "num_attention_heads", 24))
            head_dim_m = int(getattr(transformer.config, "attention_head_dim", 128))
            inner_m = heads_m * head_dim_m
            mlp_ratio_m = float(getattr(transformer.config, "mlp_ratio", 3.0))
            mlp_hidden_m = int(round(inner_m * mlp_ratio_m))
            seq_q_m = n_txt + n_out
            seq_k_m = n_txt + n_out + sum(ref_tokens[k] for k in range(num_refs) if k not in retired_refs)
            return int(
                4 * seq_q_m * inner_m * inner_m
                + seq_q_m * (inner_m * (2 * mlp_hidden_m) + mlp_hidden_m * inner_m)
                + 2 * seq_q_m * seq_k_m * heads_m * head_dim_m
            )

        def _run_single_block(idx_s: int, hs_in: torch.Tensor) -> torch.Tensor:
            nonlocal executed_block_skips, executed_sliced_delta_skips, quality_sim_sliced_delta_count, active_refs_blocked_skips, omitted_single_block_macs
            blk = transformer.single_transformer_blocks[idx_s]
            if noisy_skip_mode == "whole_block_when_no_active_refs":
                if step_idx in noisy_reuse_steps and idx_s in noisy_skip_blocks:
                    if can_noisy_skip and noisy_delta_cache is not None and idx_s in noisy_delta_cache:
                        executed_block_skips += 1
                        ctx.skipped_block_indices.add(idx_s)
                        omitted_single_block_macs += _single_block_macs()
                        return hs_in + noisy_delta_cache[idx_s]
                    if not can_noisy_skip:
                        active_refs_blocked_skips += 1
                if (
                    can_noisy_skip
                    and noisy_delta_cache is not None
                    and record_noisy_delta_step == step_idx
                    and idx_s in noisy_skip_blocks
                ):
                    prev_hs = hs_in
                    out_hs = blk(
                        hidden_states=hs_in,
                        encoder_hidden_states=None,
                        temb_mod=single_stream_mod,
                        image_rotary_emb=concat_rotary_emb,
                    )
                    noisy_delta_cache[idx_s] = (out_hs - prev_hs).detach()
                    return out_hs
            elif noisy_skip_mode == "sliced_noisy_delta":
                if step_idx in noisy_reuse_steps and idx_s in noisy_skip_blocks:
                    if (
                        can_noisy_skip
                        and noisy_delta_cache is not None
                        and idx_s in noisy_delta_cache
                        and tuple(noisy_delta_cache[idx_s].shape) == tuple(hs_in.shape)
                    ):
                        executed_block_skips += 1
                        ctx.skipped_block_indices.add(idx_s)
                        omitted_single_block_macs += _single_block_macs()
                        return hs_in + noisy_delta_cache[idx_s]
                    if noisy_slice_delta_cache is not None and idx_s in noisy_slice_delta_cache:
                        out_hs = blk(
                            hidden_states=hs_in,
                            encoder_hidden_states=None,
                            temb_mod=single_stream_mod,
                            image_rotary_emb=concat_rotary_emb,
                        )
                        out_hs = out_hs.clone()
                        out_hs[:, n_txt : n_txt + n_out] = (
                            hs_in[:, n_txt : n_txt + n_out]
                            + noisy_slice_delta_cache[idx_s].to(device=hs_in.device, dtype=out_hs.dtype)
                        )
                        quality_sim_sliced_delta_count += 1
                        return out_hs
                if record_noisy_delta_step == step_idx and idx_s in noisy_skip_blocks:
                    prev_hs = hs_in
                    out_hs = blk(
                        hidden_states=hs_in,
                        encoder_hidden_states=None,
                        temb_mod=single_stream_mod,
                        image_rotary_emb=concat_rotary_emb,
                    )
                    if can_noisy_skip and noisy_delta_cache is not None:
                        noisy_delta_cache[idx_s] = (out_hs - prev_hs).detach()
                    if noisy_slice_delta_cache is not None:
                        noisy_slice_delta_cache[idx_s] = (
                            out_hs[:, n_txt : n_txt + n_out] - prev_hs[:, n_txt : n_txt + n_out]
                        ).detach()
                    return out_hs
            return blk(
                hidden_states=hs_in,
                encoder_hidden_states=None,
                temb_mod=single_stream_mod,
                image_rotary_emb=concat_rotary_emb,
            )

        can_noisy_skip = len(active_refs) == 0
        if dbcache_cfg is None:
            for block in transformer.transformer_blocks:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod_img=double_stream_mod_img,
                    temb_mod_txt=double_stream_mod_txt,
                    image_rotary_emb=concat_rotary_emb,
                )
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            for idx in range(num_single):
                hidden_states = _run_single_block(idx, hidden_states)
        else:
            from .naive_baselines import DBCacheBranchState, DBCacheConfig, DBCacheStats, _should_compute_dbcache

            fn = max(1, min(int(dbcache_cfg.fn_blocks), max(1, total_layers - 1)))
            bn = max(0, min(int(dbcache_cfg.bn_blocks), max(0, total_layers - fn)))
            eff_cfg = DBCacheConfig(
                fn_blocks=fn,
                bn_blocks=bn,
                max_warmup_steps=int(dbcache_cfg.max_warmup_steps),
                max_continuous_cached_steps=int(dbcache_cfg.max_continuous_cached_steps),
                residual_diff_threshold=float(dbcache_cfg.residual_diff_threshold),
            )
            dc_stats = dbcache_stats if dbcache_stats is not None else DBCacheStats(model="flux2-klein-4b", config=eff_cfg, total_blocks=total_layers)
            dc_state = dc_stats.branches.setdefault("default", DBCacheBranchState())
            active_sig = (tuple(active_refs), tuple(sorted(retired_refs)))
            if dc_state.last_active_sig is not None and active_sig != dc_state.last_active_sig:
                dc_state.prev_fn_residual = None
                dc_state.cached_mn_joint_res = None
                dc_state.continuous_cached = 0
            dc_state.last_active_sig = active_sig

            force_compute = (
                (step_idx in dbcache_force_steps)
                or bool(capture_refs)
                or bool(within_capture_refs)
                or (online_observer is not None and step_idx == online_observer.probe_step)
            )
            if fn <= num_dual:
                orig_hs = hidden_states
                for idx_b in range(fn):
                    encoder_hidden_states, hidden_states = transformer.transformer_blocks[idx_b](
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod_img=double_stream_mod_img,
                        temb_mod_txt=double_stream_mod_txt,
                        image_rotary_emb=concat_rotary_emb,
                    )
                fn_res = hidden_states[:, :n_out] - orig_hs[:, :n_out]
                joint_mid0 = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                has_cache = (
                    dc_state.cached_mn_joint_res is not None
                    and tuple(dc_state.cached_mn_joint_res.shape) == tuple(joint_mid0.shape)
                )
                if force_compute:
                    dc_state.total_calls += 1
                    dc_state.continuous_cached = 0
                    should_compute = True
                else:
                    should_compute = _should_compute_dbcache(dc_state, fn_res, cfg=eff_cfg, total_steps=total_steps)

                single_tail_start = max(0, num_single - bn)
                if not should_compute and has_cache:
                    assert dc_state.cached_mn_joint_res is not None
                    if ring_buf is not None:
                        ring_buf.release_all()
                        tail_layer = num_dual + single_tail_start
                        tail_refs = reused_refs_by_layer.get(tail_layer, [])
                        if cross_bank is not None and single_tail_start < num_single and _layer_uses_pool_triton_flux2(ctx, tail_layer, tail_refs):
                            for rk in tail_refs:
                                src_kind, src_step = _resolve_flux2_ref_source(ctx, rk, tail_layer)
                                if src_kind == "cross" and (src_step, tail_layer, rk) in cross_bank.entries:
                                    ring_buf.prefetch((src_step, tail_layer, rk), cross_bank.entries[(src_step, tail_layer, rk)])
                    hidden_states = joint_mid0 + dc_state.cached_mn_joint_res
                else:
                    for idx_b in range(fn, num_dual):
                        encoder_hidden_states, hidden_states = transformer.transformer_blocks[idx_b](
                            hidden_states=hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            temb_mod_img=double_stream_mod_img,
                            temb_mod_txt=double_stream_mod_txt,
                            image_rotary_emb=concat_rotary_emb,
                        )
                    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                    for idx_s in range(0, single_tail_start):
                        hidden_states = _run_single_block(idx_s, hidden_states)
                    dc_state.cached_mn_joint_res = (hidden_states - joint_mid0).detach()
                    dc_state.prev_fn_residual = fn_res.detach()
            else:
                for block in transformer.transformer_blocks:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod_img=double_stream_mod_img,
                        temb_mod_txt=double_stream_mod_txt,
                        image_rotary_emb=concat_rotary_emb,
                    )
                hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                fn_single = min(fn - num_dual, max(1, num_single - 1))
                orig_joint_noisy = hidden_states[:, n_txt : n_txt + n_out]
                for idx_s in range(fn_single):
                    hidden_states = _run_single_block(idx_s, hidden_states)
                fn_res = hidden_states[:, n_txt : n_txt + n_out] - orig_joint_noisy
                has_cache = (
                    dc_state.cached_mn_joint_res is not None
                    and tuple(dc_state.cached_mn_joint_res.shape) == tuple(hidden_states.shape)
                )
                if force_compute:
                    dc_state.total_calls += 1
                    dc_state.continuous_cached = 0
                    should_compute = True
                else:
                    should_compute = _should_compute_dbcache(dc_state, fn_res, cfg=eff_cfg, total_steps=total_steps)
                single_tail_start = max(fn_single, num_single - bn)
                if not should_compute and has_cache:
                    assert dc_state.cached_mn_joint_res is not None
                    if ring_buf is not None:
                        ring_buf.release_all()
                    hidden_states = hidden_states + dc_state.cached_mn_joint_res
                else:
                    mid_in = hidden_states
                    for idx_s in range(fn_single, single_tail_start):
                        hidden_states = _run_single_block(idx_s, hidden_states)
                    dc_state.cached_mn_joint_res = (hidden_states - mid_in).detach()
                    dc_state.prev_fn_residual = fn_res.detach()

            for idx_s in range(single_tail_start, num_single):
                hidden_states = _run_single_block(idx_s, hidden_states)
            dc_state.cnt += 1

        if len(active_refs) == num_refs:
            img_out_hs = hidden_states[:, n_txt:, ...]
            img_out_hs = transformer.norm_out(img_out_hs, temb)
            output = transformer.proj_out(img_out_hs)[:, :n_out, ...]
        else:
            noisy_out_hs = hidden_states[:, n_txt : n_txt + n_out, ...]
            noisy_out_hs = transformer.norm_out(noisy_out_hs, temb)
            output = transformer.proj_out(noisy_out_hs)

        return output, {
            "h2d_bytes": ctx.h2d_bytes,
            "h2d_sync_wait_s": ctx.h2d_sync_wait_s,
            "drift_records": ctx.drift_records,
            "attn_mass_records": ctx.attn_mass_records,
            "reused_refs_by_layer": reused_refs_by_layer,
            "active_refs": active_refs,
            "retired_refs": sorted(retired_refs),
            "actual_within_anchor_captures": ctx.actual_within_anchor_captures_set,
            "actual_within_origins_read": ctx.actual_within_origins_read,
            "actual_cross_origins_read": ctx.actual_cross_origins_read,
            "executed_block_skips": int(executed_block_skips),
            "executed_sliced_delta_skips": int(executed_sliced_delta_skips),
            "quality_sim_sliced_delta_count": int(quality_sim_sliced_delta_count),
            "executed_ffn_skips": int(ctx.executed_ffn_skips),
            "active_refs_blocked_skips": int(active_refs_blocked_skips),
            "skipped_block_indices": set(ctx.skipped_block_indices),
            "omitted_single_block_macs": int(omitted_single_block_macs),
            "omitted_single_ffn_macs": int(ctx.omitted_single_ffn_macs),
        }
    finally:
        if ring_buf is not None:
            ring_buf.release_all()
        for p in dual_procs:
            p.ctx = None
        for p in single_procs:
            p.ctx = None


def _sanitize_flux2_decision_against_bank(
    decision: OnlineDecision,
    cross_bank: Flux2PreRopeStepBank | None,
    ref_tokens: list[int],
    mode: str,
    *,
    current_hashes: list[str] | tuple[str, ...] | None = None,
    guard_policy: Literal["off", "slot_identity", "slot_and_drop", "strict_set"] = "slot_and_drop",
) -> OnlineDecision:
    """Apply deterministic structural identity/version guard and latent token check against ``cross_bank``."""
    if mode != "cross":
        return decision
    bank_ref_lens: dict[int, int] = {}
    if cross_bank is not None:
        bank_ref_lens = {int(k): int(v) for k, v in cross_bank.ref_tokens_by_k.items() if int(v) > 0}
        for (_, _, ref_k), val in cross_bank.entries.items():
            rk = int(ref_k)
            if rk not in bank_ref_lens:
                bank_ref_lens[rk] = int(val.seq_len) if isinstance(val, PreRopeInt8KV) else int(val[0].shape[1])
    guard = evaluate_structural_guard(
        n_refs=len(ref_tokens),
        current_hashes=current_hashes,
        bank_present_refs=set(bank_ref_lens.keys()),
        bank_ref_lens=bank_ref_lens,
        current_ref_tokens=ref_tokens,
        bank_ref_sha_by_k=cross_bank.ref_sha_by_k if cross_bank is not None else None,
        bank_source_ref_hashes=cross_bank.source_ref_hashes if cross_bank is not None else None,
        policy=guard_policy,
    )
    return apply_structural_guard_to_decision(decision, guard, mode)


def mutate_flux2_plans_from_decision(
    plans: dict[int, SCARefPlan],
    hashes: list[str],
    decision: OnlineDecision,
    cfg: Any,
    *,
    num_inference_steps: int,
) -> None:
    """Update remaining-step FLUX.2 plans in place right after the GPU probe step."""
    if getattr(cfg, "mode", "cross") == "cross":
        if int(cfg.reuse_start_cross) <= int(cfg.probe_step):
            raise ValueError(
                f"Invalid Online FLUX.2 cross config: reuse_start_cross={cfg.reuse_start_cross} "
                f"must be > probe_step={cfg.probe_step} (cannot mutate past/current probe step)."
            )
        t_starts = getattr(cfg, "tiered_start_steps", None)
        if t_starts is not None and min(int(t_starts[0]), int(t_starts[1])) <= int(cfg.probe_step):
            raise ValueError(
                f"Invalid Online FLUX.2 cross config: tiered_start_steps={t_starts} "
                f"must be > probe_step={cfg.probe_step}."
            )

    if decision.fallback_mode == "full_fresh" or not decision.reuse_refs:
        for k, p in plans.items():
            plans[k] = SCARefPlan(
                ref_idx=k,
                ref_sha256=hashes[k],
                reuse_steps=(),
                within_reuse_steps=(),
                token_mask=p.token_mask,
                retire_step=p.retire_step,
                role=p.role,
                expected_remaining_uses=p.expected_remaining_uses,
            )
        return

    n_steps = int(num_inference_steps)
    refresh_steps = tuple(
        sorted({int(r) for r in (getattr(cfg, "refresh_steps", ()) or ()) if 0 <= int(r) < n_steps})
    )
    refresh_set = set(refresh_steps)
    h_age = max(0, int(getattr(cfg, "handoff_age", 0) or 0))
    start_step_by_ref, handoff_age_by_ref = resolve_per_ref_aging_params(decision, cfg, len(plans))
    reuse_set = {int(k) for k in decision.reuse_refs}

    for k, p in plans.items():
        if k not in reuse_set:
            plans[k] = SCARefPlan(
                ref_idx=k,
                ref_sha256=hashes[k],
                reuse_steps=(),
                within_reuse_steps=(),
                token_mask=p.token_mask,
                retire_step=p.retire_step,
                role=p.role,
                expected_remaining_uses=p.expected_remaining_uses,
            )
            continue

        if cfg.mode == "cross":
            start_s_k = max(int(cfg.probe_step) + 1, int(start_step_by_ref.get(k, cfg.reuse_start_cross)))
            h_k = max(0, int(handoff_age_by_ref.get(k, h_age)))
            cur_anchor_k = max(0, start_s_k - 1)
            eff_reuse_list: list[int] = []
            eff_within_list: list[int] = []
            for s in range(start_s_k, n_steps):
                if p.retire_step is not None and s >= int(p.retire_step):
                    break
                if s in refresh_set:
                    cur_anchor_k = s
                    continue
                eff_reuse_list.append(s)
                age = s - cur_anchor_k
                if h_k > 0 and cur_anchor_k >= int(cfg.probe_step) and 1 <= age <= h_k:
                    eff_within_list.append(s)
            eff_steps = tuple(eff_reuse_list)
            eff_within = tuple(eff_within_list)
            has_cross = any(s not in eff_within for s in eff_steps)
            anc_within = max(0, start_s_k - 1)
            eff_src: int | None = 0 if (eff_steps and has_cross) else None
            eff_anc: int | None = None if (eff_steps and has_cross) else (anc_within if eff_steps else None)
        else:
            anc_step = int(cfg.within_anchor_step)
            eff_reuse_list = []
            for s in range(anc_step + 1, n_steps):
                if p.retire_step is not None and s >= int(p.retire_step):
                    break
                if s in refresh_set:
                    continue
                eff_reuse_list.append(s)
            eff_steps = tuple(eff_reuse_list)
            eff_within = eff_steps
            eff_src = None
            eff_anc = anc_step if eff_steps else None

        plans[k] = SCARefPlan(
            ref_idx=k,
            ref_sha256=hashes[k],
            reuse_steps=eff_steps,
            within_reuse_steps=eff_within,
            source_round=eff_src,
            anchor_step=eff_anc,
            token_mask=p.token_mask,
            retire_step=p.retire_step,
            role=p.role,
            expected_remaining_uses=p.expected_remaining_uses,
        )


@torch.no_grad()
def run_flux2_request(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    height: int,
    width: int,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    seed: int = 0,
    use_c1_cache: bool = False,
    c1_cache: Flux2C1Cache | None = None,
    plans: dict[int, SCARefPlan] | None = None,
    supply_mode: SupplyMode = "native",
    cross_bank: Flux2PreRopeStepBank | None = None,
    capture_steps: set[int] | tuple[int, ...] | None = None,
    capture_dtype: Literal["bf16", "int8"] = "int8",
    capture_target_refs: set[int] | None = None,
    capture_within_step: int | None = None,
    noisy_skip_blocks: tuple[int, ...] = (),
    noisy_reuse_steps: tuple[int, ...] = (),
    record_noisy_delta_step: int | None = None,
    noisy_skip_mode: Literal["whole_block_when_no_active_refs", "sliced_noisy_delta", "single_ffn_only"] = "whole_block_when_no_active_refs",
    noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
    assert_noisy_skip_executed: bool = False,
    drift_reference_bank: Flux2PreRopeStepBank | None = None,
    drift_probe_steps: tuple[int, ...] = (),
    measure_noisy_to_ref_attn: bool = False,
    measure_per_token_attn: bool = False,
    pre_step_hook: Callable[[int, dict[int, SCARefPlan], Flux2PreRopeStepBank, dict[tuple[int, int, int], Any]], None] | None = None,
    packed_int8: bool = False,
    capture_sketch_step: int | None = None,
    capture_sketch_layers: tuple[int, ...] = (0, 4, 10, 17),
    capture_sketch_pool_stride: int = 4,
    online_observer: GpuOnlineDriftObserver | None = None,
    online_anchor_banks: list[Flux2PreRopeStepBank] | None = None,
    dbcache_cfg: Any = None,
    dbcache_stats: Any = None,
    dbcache_force_steps: frozenset[int] = frozenset(),
    uninstrumented: bool = False,
    preserve_native_ref_res: bool = False,
) -> dict[str, Any]:
    """Execute one zero-offload FLUX.2-klein-4B request with selective capture & 4-tier C3 supply."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
    from .native_resolution import align_native_wh

    dev = pipe._execution_device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    hashes = list(image_hashes) if image_hashes is not None else [rgb_sha256(im) for im in images]
    req_t0 = time.perf_counter()

    # --- Stage 1: Preprocess ---
    t_pre0 = time.perf_counter()
    for img in images:
        pipe.image_processor.check_image_input(img)
    target_dims: list[tuple[int, int]] = []
    imgs_to_preprocess: list[tuple[int, Image.Image, int, int]] = []
    multiple_of = pipe.vae_scale_factor * 2
    for idx, img in enumerate(images):
        iw, ih = img.size
        if preserve_native_ref_res:
            nw, nh = align_native_wh(iw, ih, multiple_of=multiple_of, max_area=None)
            img_r = img if (nw, nh) == (iw, ih) else img.resize((nw, nh), Image.Resampling.LANCZOS)
            iw, ih = nw, nh
        else:
            if iw * ih > 1024 * 1024:
                img_r = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
                iw, ih = img_r.size
            else:
                img_r = img
            iw = (iw // multiple_of) * multiple_of
            ih = (ih // multiple_of) * multiple_of
        target_dims.append((ih, iw))
        imgs_to_preprocess.append((idx, img_r, ih, iw))

    preprocessed_tensors: dict[int, torch.Tensor] = {}
    c1_hits = 0
    c1_misses = 0
    cached_c1: dict[int, C1LatentEntry] = {}
    for idx, img_r, ih, iw in imgs_to_preprocess:
        if use_c1_cache and c1_cache is not None:
            hit = c1_cache.get(hashes[idx], ih, iw)
            if hit is not None:
                cached_c1[idx] = hit
                c1_hits += 1
                continue
        c1_misses += 1
        preprocessed_tensors[idx] = pipe.image_processor.preprocess(img_r, height=ih, width=iw, resize_mode="crop")
    preprocess_s = time.perf_counter() - t_pre0

    # --- Stage 2: C1 VAE Encode ---
    gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(seed))
    ev_vae0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
    t_vae0 = time.perf_counter()
    if ev_vae0 is not None:
        ev_vae0.record()

    image_latent_4d_list: list[torch.Tensor] = []
    packed_ref_latents: list[torch.Tensor] = []
    for idx in range(len(images)):
        if idx in cached_c1:
            ent = cached_c1[idx]
            packed = ent.packed_latent.to(device=dev, dtype=pipe.vae.dtype, non_blocking=True)
            dummy_4d = torch.empty((1, 128, ent.latent_h, ent.latent_w), device="meta")
            image_latent_4d_list.append(dummy_4d)
            packed_ref_latents.append(packed)
        else:
            img_t = preprocessed_tensors[idx].to(device=dev, dtype=pipe.vae.dtype)
            lat_4d = pipe._encode_vae_image(image=img_t, generator=gen)
            _, _, h_lat, w_lat = lat_4d.shape
            packed = pipe._pack_latents(lat_4d).squeeze(0)
            image_latent_4d_list.append(lat_4d)
            packed_ref_latents.append(packed)
            if c1_cache is not None:
                ih, iw = target_dims[idx]
                c1_cache.put(
                    C1LatentEntry(
                        ref_sha256=hashes[idx],
                        target_h=ih,
                        target_w=iw,
                        packed_latent=packed.detach(),
                        latent_h=h_lat,
                        latent_w=w_lat,
                    )
                )

    ref_ids_list: list[torch.Tensor] = []
    scale = 10
    for k, lat_4d in enumerate(image_latent_4d_list):
        _, _, h_lat, w_lat = lat_4d.shape
        t_coord = torch.tensor([scale + scale * k], dtype=torch.long)
        x_ids = torch.cartesian_prod(t_coord, torch.arange(h_lat), torch.arange(w_lat), torch.arange(1))
        ref_ids_list.append(x_ids.unsqueeze(0).to(dev))

    vae_encode_cuda_s = 0.0
    if ev_vae0 is not None:
        ev_vae1 = torch.cuda.Event(enable_timing=True)
        ev_vae1.record()
        torch.cuda.synchronize(dev)
        vae_encode_cuda_s = float(ev_vae0.elapsed_time(ev_vae1)) / 1000.0
    vae_encode_s = time.perf_counter() - t_vae0

    # --- Stage 3: Qwen3 Text Encode ---
    ev_txt0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
    t_txt0 = time.perf_counter()
    if ev_txt0 is not None:
        ev_txt0.record()
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        device=dev,
        num_images_per_prompt=1,
        max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27),
    )
    qwen3_text_encode_cuda_s = 0.0
    if ev_txt0 is not None:
        ev_txt1 = torch.cuda.Event(enable_timing=True)
        ev_txt1.record()
        torch.cuda.synchronize(dev)
        qwen3_text_encode_cuda_s = float(ev_txt0.elapsed_time(ev_txt1)) / 1000.0
    qwen3_text_encode_s = time.perf_counter() - t_txt0

    # --- Stage 4: Prepare Latents & Scheduler ---
    t_prep0 = time.perf_counter()
    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=dev,
        generator=gen,
        latents=None,
    )
    sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = int(latents.shape[1])
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, dev, sigmas=sigmas, mu=mu)
    pipe.scheduler.set_begin_index(0)
    prepare_latents_s = time.perf_counter() - t_prep0
    frontend_s = time.perf_counter() - req_t0

    # Precompute native & FP32-contiguous per-ref RoPE embeddings once per request
    ref_rotary_native: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ref_rotary_f32: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, rid in enumerate(ref_ids_list):
        cos_r, sin_r = pipe.transformer.pos_embed(rid[0])
        ref_rotary_native[k] = (cos_r, sin_r)
        ref_rotary_f32[k] = (cos_r.float().contiguous(), sin_r.float().contiguous())

    ref_latents_batched = [p.unsqueeze(0) for p in packed_ref_latents]
    eff_plans: dict[int, SCARefPlan] = (
        {k: SCARefPlan.from_obj(plans[k], k) for k in range(len(images))}
        if plans is not None
        else {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k]) for k in range(len(images))}
    )

    cap_set = {int(s) for s in capture_steps} if capture_steps else set()
    capture_bank = (
        Flux2PreRopeStepBank(
            payload_dtype=capture_dtype,
            group_size=32,
            pin_memory=(dev.type == "cuda"),
            packed_int8=bool(packed_int8),
            capture_steps=tuple(sorted(cap_set)),
            ref_sha_by_k={k: hashes[k] for k in range(len(images))},
            ref_tokens_by_k={k: int(packed_ref_latents[k].shape[0]) for k in range(len(images))},
            source_ref_hashes=tuple(str(h) for h in hashes),
            bank_version=compute_bank_version(hashes, tuple(sorted(cap_set)), capture_dtype),
        )
        if cap_set
        else None
    )
    capture_stream = torch.cuda.Stream(device=dev, priority=-1) if (cap_set and dev.type == "cuda") else None
    eff_sk_step = capture_sketch_step
    eff_sk_layers = tuple(int(l) for l in capture_sketch_layers)
    eff_sk_stride = int(capture_sketch_pool_stride)
    if eff_sk_step is None and online_observer is not None:
        if online_observer.cfg.mode == "within":
            eff_sk_step = int(online_observer.probe_step)
            eff_sk_layers = tuple(sorted(online_observer.probe_layers))
            eff_sk_stride = int(online_observer.cfg.pool_stride)
        elif online_observer.cfg.mode == "cross" and cap_set:
            eff_sk_step = int(online_observer.probe_step)
            eff_sk_layers = tuple(sorted(online_observer.probe_layers))
            eff_sk_stride = int(online_observer.cfg.pool_stride)
    capture_sketch_bank = (
        GpuSketchBank(
            probe_step=int(eff_sk_step),
            probe_layers=eff_sk_layers,
            pool_stride=eff_sk_stride,
            n_refs=len(images),
            ref_sha_by_k={k: str(hashes[k]) for k in range(len(images))},
            source_ref_hashes=tuple(str(h) for h in hashes),
        )
        if (not uninstrumented and eff_sk_step is not None)
        else None
    )
    if online_observer is not None and online_observer.cfg.mode == "within" and capture_sketch_bank is not None:
        if online_observer.sketch_banks:
            online_observer.sketch_banks[0] = capture_sketch_bank
        else:
            online_observer.sketch_banks.append(capture_sketch_bank)

    heads = int(pipe.transformer.config.num_attention_heads)
    head_dim = int(pipe.transformer.config.attention_head_dim)
    ref_tok_list = [int(p.shape[0]) for p in packed_ref_latents]
    total_seq = int(prompt_embeds.shape[1]) + image_seq_len + sum(ref_tok_list)

    resident_gpu_bank: dict[tuple[int, int, int], Any] = {}
    resident_preload_s = 0.0
    has_cross_reuse = any(eff_plans[k].reuse_steps for k in range(len(images))) and (
        cross_bank is not None or pre_step_hook is not None
    )
    if not uninstrumented and supply_mode == "resident" and cross_bank is not None and cross_bank.entries and has_cross_reuse:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_res0 = time.perf_counter()
        needed_steps = {s for k in range(len(images)) for s in eff_plans[k].reuse_steps}
        for (s_idx, l_idx, rk), val in cross_bank.entries.items():
            anc = eff_plans[rk].anchor_step
            target_s = int(anc) if anc is not None else int(s_idx)
            if s_idx == target_s and (s_idx in needed_steps or anc is not None):
                resident_gpu_bank[(s_idx, l_idx, rk)] = (
                    val.to(dev) if isinstance(val, PreRopeInt8KV) else (val[0].to(dev), val[1].to(dev))
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        resident_preload_s = time.perf_counter() - t_res0

    slot_pool: LastReaderSlotPool | None = None
    ring_buf: BoundedPinnedRingBuffer | None = None
    if not uninstrumented and has_cross_reuse and supply_mode in ("resident", "async_h2d_bf16", "async_h2d_int8"):
        slot_pool = LastReaderSlotPool((1, total_seq, heads, head_dim), n_slots=2, dtype=torch.bfloat16, device=dev)
        if supply_mode in ("async_h2d_bf16", "async_h2d_int8") and ref_tok_list:
            ring_buf = BoundedPinnedRingBuffer(
                max_tokens=max(ref_tok_list),
                heads=heads,
                head_dim=head_dim,
                mode="int8" if supply_mode == "async_h2d_int8" else "bf16",
                group_size=32,
                n_slots=max(8, 2 * len(images) + 2),
                device=dev,
                packed_int8=bool(packed_int8),
            )

    within_kv_by_ref: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    if uninstrumented:
        dual_procs, single_procs, orig_dual, orig_single = [], [], [], []
    else:
        dual_procs, single_procs, orig_dual, orig_single = install_sca_processors(pipe.transformer)
    noisy_delta_cache: dict[int, torch.Tensor] = {}
    noisy_slice_delta_cache: dict[int, torch.Tensor] = {}
    noisy_ffn_cache: dict[int, torch.Tensor] = {}
    within_anchor_step_by_ref: dict[int, int] = {}
    actual_within_captures_set: set[tuple[int, int, int]] = set()
    actual_within_origins_read_set: set[int] = set()
    actual_cross_origins_read_set: set[int] = set()
    total_block_skips = 0
    total_sliced_delta_skips = 0
    total_quality_sim_sliced_delta = 0
    total_ffn_skips = 0
    total_active_refs_blocked_skips = 0
    all_skipped_block_indices: set[int] = set()
    omitted_block_macs = 0
    omitted_ffn_macs = 0
    if noisy_ffn_ctrl is not None:
        noisy_ffn_ctrl.reset_request()
    step_timings_s: list[float] = []
    h2d_sync_wait_s = 0.0
    h2d_unfused_bytes = 0
    drift_records: list[dict[str, Any]] = []
    attn_mass_records: list[dict[str, Any]] = []
    step_active_refs: list[tuple[int, ...]] = []
    step_kv_refs: list[tuple[int, ...]] = []
    reused_by_step_layer: dict[tuple[int, int], list[int]] = {}
    use_triton_flag = triton_available() and dev.type == "cuda"
    online_decision: OnlineDecision | None = None

    ev_den0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
    eff_within_capture_steps: set[int] = set()
    if capture_within_step is not None:
        eff_within_capture_steps.add(int(capture_within_step))
    if not uninstrumented and online_observer is not None:
        ocfg = online_observer.cfg
        if ocfg.mode == "within":
            if capture_within_step is None:
                eff_within_capture_steps.add(int(ocfg.within_anchor_step))
        else:
            h_vals = [int(getattr(ocfg, "handoff_age", 0) or 0)]
            h_tier = getattr(ocfg, "handoff_age_by_tier", None)
            if h_tier:
                h_vals.extend(int(x) for x in h_tier if x is not None)
            if any(h > 0 for h in h_vals) and capture_within_step is None:
                eff_within_capture_steps.add(max(0, int(ocfg.reuse_start_cross) - 1))
                t_starts = getattr(ocfg, "tiered_start_steps", None)
                if t_starts:
                    for st_t in t_starts:
                        eff_within_capture_steps.add(max(0, int(st_t) - 1))
            for r_step in (getattr(ocfg, "refresh_steps", ()) or ()):
                eff_within_capture_steps.add(int(r_step))
    t_den0 = time.perf_counter()
    if ev_den0 is not None:
        ev_den0.record()
    try:
        for i, t in enumerate(timesteps):
            st0 = time.perf_counter()
            if uninstrumented:
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                latent_model_input = torch.cat([latents, *ref_latents_batched], dim=1).to(pipe.transformer.dtype)
                lat_ids_3d = latent_ids if latent_ids.ndim == 3 else latent_ids.unsqueeze(0)
                ref_ids_3d = [rid if rid.ndim == 3 else rid.unsqueeze(0) for rid in ref_ids_list]
                concat_ids = torch.cat([lat_ids_3d, *ref_ids_3d], dim=1)
                txt_ids_in = text_ids if text_ids.ndim == 3 else text_ids.unsqueeze(0)
                noise_pred = pipe.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep / 1000,
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=txt_ids_in,
                    img_ids=concat_ids,
                    return_dict=False,
                )[0][:, :image_seq_len]
                step_active_refs.append(tuple(range(len(images))))
                step_kv_refs.append(tuple(range(len(images))))
            else:
                if pre_step_hook is not None and cross_bank is not None:
                    pre_step_hook(i, eff_plans, cross_bank, resident_gpu_bank)
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                if i in cap_set:
                    target_refs = set(range(len(images))) if capture_target_refs is None else set(capture_target_refs)
                else:
                    target_refs = set()
                if i in eff_within_capture_steps:
                    within_cap = {
                        k
                        for k in range(len(images))
                        if i not in eff_plans[k].reuse_steps
                        and (eff_plans[k].retire_step is None or i < int(eff_plans[k].retire_step))
                    }
                    for k_wc in within_cap:
                        within_anchor_step_by_ref[k_wc] = i
                else:
                    within_cap = set()
                noise_pred, step_meta = _run_transformer_step(
                    pipe.transformer,
                    noisy_latents=latents,
                    latent_ids=latent_ids,
                    ref_latents_list=ref_latents_batched,
                    ref_ids_list=ref_ids_list,
                    ref_rotary_native=ref_rotary_native,
                    ref_rotary_f32=ref_rotary_f32,
                    prompt_embeds=prompt_embeds,
                    text_ids=text_ids,
                    timestep=timestep / 1000,
                    step_idx=i,
                    plans=eff_plans,
                    cross_bank=cross_bank,
                    within_kv_by_ref=within_kv_by_ref,
                    capture_refs=target_refs,
                    within_capture_refs=within_cap,
                    capture_bank=capture_bank,
                    capture_stream=capture_stream,
                    supply_mode=supply_mode,
                    resident_gpu_bank=resident_gpu_bank,
                    ring_buf=ring_buf,
                    slot_pool=slot_pool,
                    use_triton=use_triton_flag,
                    dual_procs=dual_procs,
                    single_procs=single_procs,
                    drift_reference_bank=drift_reference_bank,
                    collect_drift=i in drift_probe_steps,
                    measure_noisy_to_ref_attn=measure_noisy_to_ref_attn,
                    measure_per_token_attn=measure_per_token_attn,
                    noisy_skip_blocks=noisy_skip_blocks,
                    noisy_reuse_steps=noisy_reuse_steps,
                    noisy_delta_cache=noisy_delta_cache if noisy_skip_blocks else None,
                    record_noisy_delta_step=record_noisy_delta_step,
                    noisy_skip_mode=noisy_skip_mode,
                    noisy_slice_delta_cache=noisy_slice_delta_cache if noisy_skip_blocks else None,
                    noisy_ffn_ctrl=noisy_ffn_ctrl,
                    noisy_ffn_cache=noisy_ffn_cache,
                    within_anchor_step_by_ref=within_anchor_step_by_ref,
                    capture_sketch_bank=capture_sketch_bank,
                    online_observer=online_observer,
                    dbcache_cfg=dbcache_cfg,
                    dbcache_stats=dbcache_stats,
                    dbcache_force_steps=dbcache_force_steps,
                    total_steps=num_inference_steps,
                )
                h2d_sync_wait_s += float(step_meta["h2d_sync_wait_s"])
                h2d_unfused_bytes += int(step_meta["h2d_bytes"])
                drift_records.extend(step_meta["drift_records"])
                attn_mass_records.extend(step_meta["attn_mass_records"])
                actual_within_captures_set.update(step_meta["actual_within_anchor_captures"])
                actual_within_origins_read_set.update(step_meta["actual_within_origins_read"])
                actual_cross_origins_read_set.update(step_meta["actual_cross_origins_read"])
                total_block_skips += int(step_meta["executed_block_skips"])
                total_sliced_delta_skips += int(step_meta["executed_sliced_delta_skips"])
                total_quality_sim_sliced_delta += int(step_meta["quality_sim_sliced_delta_count"])
                total_ffn_skips += int(step_meta["executed_ffn_skips"])
                total_active_refs_blocked_skips += int(step_meta["active_refs_blocked_skips"])
                all_skipped_block_indices.update(step_meta["skipped_block_indices"])
                omitted_block_macs += int(step_meta["omitted_single_block_macs"])
                omitted_ffn_macs += int(step_meta["omitted_single_ffn_macs"])
                step_active_refs.append(tuple(step_meta["active_refs"]))
                retired_set = set(step_meta["retired_refs"])
                step_kv_refs.append(tuple(k for k in range(len(images)) if k not in retired_set))
                for l_idx, rlist in step_meta["reused_refs_by_layer"].items():
                    if rlist:
                        reused_by_step_layer[(i, l_idx)] = rlist

            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if not uninstrumented and online_observer is not None and i == online_observer.probe_step and online_decision is None:
                online_decision = online_observer.finalize_and_decide()
                if online_anchor_banks and 0 <= online_decision.selected_anchor_idx < len(online_anchor_banks):
                    cross_bank = online_anchor_banks[online_decision.selected_anchor_idx]
                online_decision = _sanitize_flux2_decision_against_bank(
                    online_decision,
                    cross_bank,
                    ref_tok_list,
                    online_observer.cfg.mode,
                    current_hashes=hashes,
                    guard_policy=online_observer.cfg.structural_guard_policy,
                )
                online_observer.decision = online_decision
                mutate_flux2_plans_from_decision(
                    eff_plans, hashes, online_decision, online_observer.cfg, num_inference_steps=num_inference_steps
                )
                has_active_cross = (
                    any(
                        any(s not in eff_plans[k].within_reuse_steps for s in eff_plans[k].reuse_steps)
                        for k in range(len(images))
                    )
                    and online_observer.cfg.mode == "cross"
                    and cross_bank is not None
                )
                if has_active_cross and supply_mode in ("resident", "async_h2d_bf16", "async_h2d_int8"):
                    if slot_pool is None:
                        slot_pool = LastReaderSlotPool((1, total_seq, heads, head_dim), n_slots=2, dtype=torch.bfloat16, device=dev)
                    if supply_mode in ("async_h2d_bf16", "async_h2d_int8") and ring_buf is None and ref_tok_list:
                        ring_buf = BoundedPinnedRingBuffer(
                            max_tokens=max(ref_tok_list),
                            heads=heads,
                            head_dim=head_dim,
                            mode="int8" if supply_mode == "async_h2d_int8" else "bf16",
                            group_size=32,
                            n_slots=max(8, 2 * len(images) + 2),
                            device=dev,
                            packed_int8=bool(packed_int8),
                        )
                    if supply_mode == "resident" and not resident_gpu_bank and cross_bank is not None:
                        t_res1 = time.perf_counter()
                        needed_steps = {s for k in range(len(images)) for s in eff_plans[k].reuse_steps}
                        for (s_idx, l_idx, rk), val in cross_bank.entries.items():
                            anc = eff_plans[rk].anchor_step
                            target_s = int(anc) if anc is not None else int(s_idx)
                            if s_idx == target_s and (s_idx in needed_steps or anc is not None):
                                resident_gpu_bank[(s_idx, l_idx, rk)] = (
                                    val.to(dev) if isinstance(val, PreRopeInt8KV) else (val[0].to(dev), val[1].to(dev))
                                )
                        resident_preload_s += time.perf_counter() - t_res1
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            step_timings_s.append(time.perf_counter() - st0)
        if capture_bank is not None and capture_stream is not None:
            capture_bank.finalize_stream(capture_stream)
    finally:
        if not uninstrumented:
            restore_sca_processors(pipe.transformer, orig_dual, orig_single)
        if noisy_ffn_ctrl is not None:
            noisy_ffn_ctrl.clear()

    denoise_cuda_s = 0.0
    if ev_den0 is not None:
        ev_den1 = torch.cuda.Event(enable_timing=True)
        ev_den1.record()
        torch.cuda.synchronize(dev)
        denoise_cuda_s = float(ev_den0.elapsed_time(ev_den1)) / 1000.0
    denoise_s = time.perf_counter() - t_den0

    # --- Stage 6: VAE Decode ---
    ev_dec0 = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
    t_dec0 = time.perf_counter()
    if ev_dec0 is not None:
        ev_dec0.record()
    unpacked = pipe._unpack_latents_with_ids(latents, latent_ids)
    latents_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked.device, unpacked.dtype)
    latents_bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        unpacked.device, unpacked.dtype
    )
    unpacked = unpacked * latents_bn_std + latents_bn_mean
    unpacked = pipe._unpatchify_latents(unpacked)
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0]
    out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
    vae_decode_cuda_s = 0.0
    if ev_dec0 is not None:
        ev_dec1 = torch.cuda.Event(enable_timing=True)
        ev_dec1.record()
        torch.cuda.synchronize(dev)
        vae_decode_cuda_s = float(ev_dec0.elapsed_time(ev_dec1)) / 1000.0
    vae_decode_s = time.perf_counter() - t_dec0

    total_request_s = time.perf_counter() - req_t0
    h2d_bytes = ring_buf.h2d_bytes if ring_buf is not None else h2d_unfused_bytes
    ring_bytes = ring_buf.ring_cpu_bytes if ring_buf is not None else 0
    ring_profile = ring_buf.profile_stats() if ring_buf is not None else None
    pool_stats = slot_pool.stats() if slot_pool is not None else None

    resident_gpu_bank.clear()
    within_kv_by_ref.clear()
    ring_buf = None
    slot_pool = None
    gc.collect()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    mac_nat, mac_meth = estimate_flux2_macs(
        pipe.transformer,
        n_txt=int(prompt_embeds.shape[1]),
        n_out=image_seq_len,
        ref_tokens=ref_tok_list,
        step_active_refs=step_active_refs,
        step_kv_refs=step_kv_refs,
        reused_by_step_layer=reused_by_step_layer,
    )
    omitted_ctrl_ffn_macs = int(noisy_ffn_ctrl.omitted_ffn_macs) if noisy_ffn_ctrl is not None else 0
    eff_mac_meth = max(
        1 if mac_nat > 0 else 0,
        int(mac_meth) - int(omitted_block_macs) - int(omitted_ffn_macs) - omitted_ctrl_ffn_macs,
    )
    compute_skip_executed = bool((total_block_skips + total_ffn_skips) > 0)
    noisy_skip_audit: dict[str, Any] = {
        "noisy_skip_mode": str(noisy_skip_mode),
        "requested_skip_blocks": [int(x) for x in noisy_skip_blocks],
        "requested_reuse_steps": [int(x) for x in noisy_reuse_steps],
        "record_noisy_delta_step": record_noisy_delta_step,
        "executed_block_skips": int(total_block_skips),
        "executed_sliced_delta_skips": int(total_sliced_delta_skips),
        "quality_sim_sliced_delta_count": int(total_quality_sim_sliced_delta),
        "executed_ffn_skips": int(total_ffn_skips),
        "compute_skip_executed": compute_skip_executed,
        "active_refs_blocked_skips": int(total_active_refs_blocked_skips),
        "skipped_block_indices": sorted(all_skipped_block_indices),
        "omitted_block_macs": int(omitted_block_macs),
        "omitted_ffn_macs": int(omitted_ffn_macs + omitted_ctrl_ffn_macs),
        "noisy_ffn_audit": noisy_ffn_ctrl.audit_dict() if noisy_ffn_ctrl is not None else None,
    }
    if assert_noisy_skip_executed:
        if (
            noisy_skip_blocks
            and noisy_reuse_steps
            and (total_block_skips + total_ffn_skips + total_quality_sim_sliced_delta) == 0
        ):
            raise RuntimeError(
                f"assert_noisy_skip_executed failed for FLUX.2: noisy_skip_mode={noisy_skip_mode!r}, "
                f"noisy_skip_blocks={noisy_skip_blocks}, noisy_reuse_steps={noisy_reuse_steps}, "
                f"audit={noisy_skip_audit}"
            )
        if noisy_ffn_ctrl is not None:
            noisy_ffn_ctrl.assert_executed_if_configured()

    refresh_cfg = (
        {
            int(r)
            for r in (getattr(online_observer.cfg, "refresh_steps", ()) or ())
            if 0 <= int(r) < int(num_inference_steps)
        }
        if online_observer is not None
        else set()
    )
    reuse_active = online_decision is None or online_decision.fallback_mode != "full_fresh"
    n_fresh_steps = 0
    n_within_steps = 0
    n_cross_steps = 0
    n_refresh_steps = 0
    for s_idx in range(int(num_inference_steps)):
        active_step_refs = [
            k
            for k in range(len(images))
            if eff_plans[k].retire_step is None or s_idx < int(eff_plans[k].retire_step)
        ]
        s_within = any(s_idx in eff_plans[k].within_reuse_steps for k in active_step_refs)
        s_cross = any(
            (s_idx in eff_plans[k].reuse_steps) and (s_idx not in eff_plans[k].within_reuse_steps)
            for k in active_step_refs
        )
        if s_within:
            n_within_steps += 1
        if s_cross:
            n_cross_steps += 1
        if not s_within and not s_cross:
            n_fresh_steps += 1
        if reuse_active and s_idx in refresh_cfg and not s_within and not s_cross:
            n_refresh_steps += 1

    action_audit: dict[str, Any] = {
        "n_fresh_steps": int(n_fresh_steps),
        "n_within_steps": int(n_within_steps),
        "n_cross_steps": int(n_cross_steps),
        "n_refresh_steps": int(n_refresh_steps),
        "n_fresh_calls": int(n_fresh_steps),
        "n_within_calls": int(n_within_steps),
        "n_cross_calls": int(n_cross_steps),
        "actual_within_anchor_captures": [list(x) for x in sorted(actual_within_captures_set)],
        "actual_within_origins_read": sorted(actual_within_origins_read_set),
        "actual_cross_origins_read": sorted(actual_cross_origins_read_set),
        "noisy_ffn_audit": noisy_ffn_ctrl.audit_dict() if noisy_ffn_ctrl is not None else None,
        "noisy_skip_audit": noisy_skip_audit,
        "late_cfg_audit": None,
        "n_noisy_skipped_sites": len(noisy_ffn_ctrl.executed_skip_sites) if noisy_ffn_ctrl is not None else 0,
        "n_noisy_skipped_blocks": int(total_block_skips),
        "quality_sim_sliced_delta_count": int(total_quality_sim_sliced_delta),
        "n_late_cfg_skipped_steps": 0,
    }
    non_denoise_s = frontend_s + vae_decode_s
    return {
        "image": out_img,
        "rgb_sha256": rgb_sha256(out_img),
        "supply_mode": supply_mode,
        "timings": {
            "preprocess_s": preprocess_s,
            "vae_encode_s": vae_encode_s,
            "vae_encode_cuda_s": vae_encode_cuda_s,
            "qwen3_text_encode_s": qwen3_text_encode_s,
            "qwen3_text_encode_cuda_s": qwen3_text_encode_cuda_s,
            "prepare_latents_s": prepare_latents_s,
            "frontend_s": frontend_s,
            "denoise_s": denoise_s,
            "denoise_cuda_s": denoise_cuda_s,
            "resident_preload_s": float(resident_preload_s),
            "step_timings_s": step_timings_s,
            "vae_decode_s": vae_decode_s,
            "vae_decode_cuda_s": vae_decode_cuda_s,
            "non_denoise_s": non_denoise_s,
            "total_request_s": total_request_s,
            "h2d_sync_wait_s": h2d_sync_wait_s,
        },
        "tokens": {
            "n_ref_tokens": sum(ref_tok_list),
            "per_ref_tokens": ref_tok_list,
            "n_txt_tokens": int(prompt_embeds.shape[1]),
            "n_out_tokens": image_seq_len,
        },
        "geometry": {
            "resolution_mode": "native" if preserve_native_ref_res else str(height),
            "target_hw": [int(height), int(width)],
            "ref_dims_hw": [list(d) for d in target_dims],
        },
        "theoretical_native_macs": mac_nat,
        "theoretical_method_macs": eff_mac_meth,
        "theoretical_macs_speedup": float(mac_nat) / float(eff_mac_meth) if eff_mac_meth else 1.0,
        "noisy_skip_audit": noisy_skip_audit,
        "action_audit": action_audit,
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
        "capture_bank": capture_bank,
        "capture_bytes": int(capture_bank.nbytes) if capture_bank is not None else 0,
        "capture_encode_s": float(capture_bank.encode_seconds) if capture_bank is not None else 0.0,
        "capture_d2h_s": float(capture_bank.d2h_seconds) if capture_bank is not None else 0.0,
        "c1_stats": {"hits": c1_hits, "misses": c1_misses},
        "drift_records": drift_records,
        "attn_mass_records": attn_mass_records,
        "peak_vram_mib": peak_vram_mib,
    }


# ---------------------------------------------------------------------------
# 3-Tier Async KV Engine (Supporting PreRopeInt8KV & BF16 Bundles)
# ---------------------------------------------------------------------------


def estimate_payload_nbytes(payload: Any) -> int:
    if isinstance(payload, PreRopeInt8KV):
        return int(payload.compressed_bytes)
    if isinstance(payload, torch.Tensor):
        return int(payload.numel() * payload.element_size())
    if isinstance(payload, dict):
        if "nbytes" in payload and isinstance(payload["nbytes"], (int, float)) and len(payload) <= 3:
            return int(payload["nbytes"])
        return sum(estimate_payload_nbytes(v) for k, v in payload.items() if k != "meta")
    if isinstance(payload, (list, tuple)):
        return sum(estimate_payload_nbytes(v) for v in payload)
    return 0


def _pin_payload(payload: Any, enable_pin: bool) -> Any:
    if isinstance(payload, PreRopeInt8KV):
        if enable_pin:
            is_pinned = payload.packed_blob.is_pinned() if payload.packed_blob is not None else payload.k_int8.is_pinned()
            if not is_pinned:
                try:
                    return payload.pin_memory()
                except RuntimeError:
                    return payload
        return payload
    if isinstance(payload, torch.Tensor):
        cpu_t = payload if (payload.device.type == "cpu" and payload.is_contiguous()) else payload.detach().to("cpu").contiguous()
        if enable_pin and not cpu_t.is_pinned():
            try:
                return cpu_t.pin_memory()
            except RuntimeError:
                return cpu_t
        return cpu_t
    if isinstance(payload, dict):
        return {k: _pin_payload(v, enable_pin) for k, v in payload.items()}
    if isinstance(payload, list):
        return [_pin_payload(v, enable_pin) for v in payload]
    if isinstance(payload, tuple):
        return tuple(_pin_payload(v, enable_pin) for v in payload)
    return payload


def _copy_payload_to_device(
    payload: Any,
    device: torch.device,
    *,
    non_blocking: bool,
    cancel_flag: threading.Event,
    chunk_bytes: int | None,
    pace_bw_gbps: float | None,
    copy_lock: threading.Lock,
) -> Any | None:
    if cancel_flag.is_set():
        return None
    if isinstance(payload, PreRopeInt8KV):
        if payload.packed_blob is not None:
            copied_blob = _copy_payload_to_device(
                payload.packed_blob,
                device,
                non_blocking=non_blocking,
                cancel_flag=cancel_flag,
                chunk_bytes=chunk_bytes,
                pace_bw_gbps=pace_bw_gbps,
                copy_lock=copy_lock,
            )
            if copied_blob is None:
                return None
            return unpack_packed_int8_blob(
                copied_blob,
                shape=payload.shape,
                layout=payload.layout,
                group_size=payload.group_size,
                scale_dtype=payload.scale_dtype,
            )
        out_tensors = []
        for t in (payload.k_int8, payload.k_scale, payload.v_int8, payload.v_scale):
            c = _copy_payload_to_device(
                t,
                device,
                non_blocking=non_blocking,
                cancel_flag=cancel_flag,
                chunk_bytes=chunk_bytes,
                pace_bw_gbps=pace_bw_gbps,
                copy_lock=copy_lock,
            )
            if c is None:
                return None
            out_tensors.append(c)
        return PreRopeInt8KV(
            k_int8=out_tensors[0],
            k_scale=out_tensors[1],
            v_int8=out_tensors[2],
            v_scale=out_tensors[3],
            layout=payload.layout,
            group_size=payload.group_size,
            scale_dtype=payload.scale_dtype,
            shape=payload.shape,
        )
    if isinstance(payload, torch.Tensor):
        if device.type != "cuda":
            return payload.clone()
        flat = payload.contiguous()
        nbytes = flat.numel() * flat.element_size()
        if chunk_bytes is None or chunk_bytes <= 0 or nbytes <= chunk_bytes:
            with copy_lock:
                if cancel_flag.is_set():
                    return None
                t0 = time.perf_counter()
                dst = flat.to(device=device, non_blocking=non_blocking)
                if pace_bw_gbps is not None and pace_bw_gbps > 0:
                    torch.cuda.current_stream(device).synchronize()
                    target_s = nbytes / (pace_bw_gbps * 1e9)
                    elapsed = time.perf_counter() - t0
                    if target_s > elapsed:
                        time.sleep(target_s - elapsed)
            return None if cancel_flag.is_set() else dst

        dst = torch.empty_like(flat, device=device)
        flat_1d = flat.view(-1)
        dst_1d = dst.view(-1)
        elems_per_chunk = max(1, chunk_bytes // max(1, flat.element_size()))
        total_elems = flat_1d.numel()
        for start in range(0, total_elems, elems_per_chunk):
            if cancel_flag.is_set():
                return None
            end = min(total_elems, start + elems_per_chunk)
            c_bytes = (end - start) * flat.element_size()
            with copy_lock:
                if cancel_flag.is_set():
                    return None
                t0 = time.perf_counter()
                dst_1d[start:end].copy_(flat_1d[start:end], non_blocking=non_blocking)
                if pace_bw_gbps is not None and pace_bw_gbps > 0:
                    torch.cuda.current_stream(device).synchronize()
                    target_s = c_bytes / (pace_bw_gbps * 1e9)
                    elapsed = time.perf_counter() - t0
                    if target_s > elapsed:
                        time.sleep(target_s - elapsed)
        return None if cancel_flag.is_set() else dst

    if isinstance(payload, dict):
        out = {}
        for k, v in payload.items():
            c = _copy_payload_to_device(
                v,
                device,
                non_blocking=non_blocking,
                cancel_flag=cancel_flag,
                chunk_bytes=chunk_bytes,
                pace_bw_gbps=pace_bw_gbps,
                copy_lock=copy_lock,
            )
            if c is None and v is not None:
                return None
            out[k] = c
        return out
    if isinstance(payload, (list, tuple)):
        items = []
        for v in payload:
            c = _copy_payload_to_device(
                v,
                device,
                non_blocking=non_blocking,
                cancel_flag=cancel_flag,
                chunk_bytes=chunk_bytes,
                pace_bw_gbps=pace_bw_gbps,
                copy_lock=copy_lock,
            )
            if c is None and v is not None:
                return None
            items.append(c)
        return tuple(items) if isinstance(payload, tuple) else items
    return payload


@dataclass(frozen=True)
class L1CacheKey:
    tenant_scope: str
    ref_sha256: str
    model_ver: str
    res_policy: str
    rope_mode: str

    @classmethod
    def build(
        cls,
        *,
        tenant_id: str,
        ref_sha256: str,
        model_ver: str = "flux2-klein-4b",
        res_policy: str = "512",
        rope_mode: str = "pre_rope_int8",
        role: str = "S2_private",
    ) -> L1CacheKey:
        scope = "__public_s5__" if role == "S5_public" else str(tenant_id)
        return cls(
            tenant_scope=scope,
            ref_sha256=str(ref_sha256),
            model_ver=str(model_ver),
            res_policy=str(res_policy),
            rope_mode=str(rope_mode),
        )


@dataclass
class L1Entry:
    key: L1CacheKey
    payload: Any
    nbytes: int
    role: str
    expected_remaining_uses: int
    compute_saved_ms: float
    created_seq: int
    last_access_seq: int
    hit_count: int = 0


class L1HostPagedPool:
    """Value-density bounded L1 host pool with S5 public floor protection."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[L1CacheKey, L1Entry] = OrderedDict()
        self._bytes_used = 0
        self._seq = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _select_victim(self) -> L1CacheKey:
        victim_key = None
        victim_score = None
        for k, entry in self._entries.items():
            density = (max(0, entry.expected_remaining_uses) * entry.compute_saved_ms) / max(1, entry.nbytes)
            score = (density, entry.last_access_seq)
            if victim_score is None or score < victim_score:
                victim_score = score
                victim_key = k
        assert victim_key is not None
        return victim_key

    def put(
        self,
        key: L1CacheKey,
        payload: Any,
        *,
        nbytes: int | None = None,
        role: str = "S2_private",
        expected_remaining_uses: int = 1,
        compute_saved_ms: float = 0.0,
    ) -> bool:
        size = int(nbytes) if nbytes is not None else estimate_payload_nbytes(payload)
        if size <= 0 or size > self.max_bytes:
            return False
        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                self._bytes_used -= old.nbytes
            while self._bytes_used + size > self.max_bytes and self._entries:
                vk = self._select_victim()
                victim = self._entries.pop(vk)
                self._bytes_used -= victim.nbytes
                self.evictions += 1
            self._seq += 1
            self._entries[key] = L1Entry(
                key=key,
                payload=payload,
                nbytes=size,
                role=role,
                expected_remaining_uses=int(expected_remaining_uses),
                compute_saved_ms=float(compute_saved_ms),
                created_seq=self._seq,
                last_access_seq=self._seq,
            )
            self._bytes_used += size
            return True

    def get(self, key: L1CacheKey, *, decrement_remaining_use: bool = False, incoming_expected_uses: int | None = None) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            self._seq += 1
            entry.last_access_seq = self._seq
            entry.hit_count += 1
            if entry.role == "S5_public":
                floor_uses = max(1, int(incoming_expected_uses)) if incoming_expected_uses is not None else 1
                if decrement_remaining_use and entry.expected_remaining_uses > floor_uses:
                    entry.expected_remaining_uses -= 1
                else:
                    entry.expected_remaining_uses = max(entry.expected_remaining_uses, floor_uses)
            elif decrement_remaining_use and entry.expected_remaining_uses > 0:
                entry.expected_remaining_uses -= 1
            self._entries.move_to_end(key, last=True)
            return entry.payload

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tot = self.hits + self.misses
            return {
                "entries": len(self._entries),
                "bytes_used": self._bytes_used,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": self.hits / tot if tot else 0.0,
                "evictions": self.evictions,
            }


@dataclass
class L2StagedBundle:
    key: L1CacheKey
    payload: Any
    nbytes: int


class L2PinnedStagingPool:
    def __init__(self, max_bytes: int, use_cuda_pin: bool = True) -> None:
        self.max_bytes = int(max_bytes)
        self.use_cuda_pin = bool(use_cuda_pin and torch.cuda.is_available())
        self._bundles: OrderedDict[L1CacheKey, L2StagedBundle] = OrderedDict()
        self._bytes_used = 0
        self._lock = threading.Lock()

    def stage(self, key: L1CacheKey, payload: Any, *, nbytes: int | None = None) -> L2StagedBundle | None:
        size = int(nbytes) if nbytes is not None else estimate_payload_nbytes(payload)
        if size > self.max_bytes or size <= 0:
            return None
        pinned_payload = _pin_payload(payload, self.use_cuda_pin)
        with self._lock:
            if key in self._bundles:
                self._bytes_used -= self._bundles.pop(key).nbytes
            while self._bytes_used + size > self.max_bytes and self._bundles:
                self._bytes_used -= self._bundles.popitem(last=False)[1].nbytes
            b = L2StagedBundle(key=key, payload=pinned_payload, nbytes=size)
            self._bundles[key] = b
            self._bytes_used += size
            return b

    def get(self, key: L1CacheKey) -> L2StagedBundle | None:
        with self._lock:
            b = self._bundles.get(key)
            if b is not None:
                self._bundles.move_to_end(key, last=True)
            return b


@dataclass
class InFlightTransfer:
    ref_k: int
    slot_id: int
    nbytes: int
    readers_remaining: int
    state: str = "TRANSFERRING"
    cancelled: bool = False
    ready_event: Any = None
    reclaim_event: Any = None
    payload: Any = None
    done_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    worker_thread: threading.Thread | None = None
    start_ts: float = 0.0
    end_ts: float = 0.0


class L3GpuBundleStaging:
    """Bounded L3 GPU double-buffer for asynchronous bundle pre-staging in 2-session contention."""

    def __init__(self, *, device: str | torch.device, max_slots: int = 6, max_bytes: int = 2 * 1024**3, copy_lock: threading.Lock | None = None) -> None:
        self.device = torch.device(device)
        self._is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.copy_stream = torch.cuda.Stream(device=self.device, priority=-1) if self._is_cuda else None
        self.max_slots = max(1, int(max_slots))
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._copy_lock = copy_lock or threading.Lock()
        self._free_slots = list(range(self.max_slots))
        self._slot_reclaim_events: dict[int, Any] = {}
        self._active: dict[int, InFlightTransfer] = {}
        self._bytes_used = 0

    def start_async_transfer(
        self,
        *,
        ref_k: int,
        payload: Any,
        nbytes: int,
        pace_bw_gbps: float | None,
        chunk_bytes: int = 2 * 1024 * 1024,
        use_background_thread: bool = True,
    ) -> InFlightTransfer | None:
        with self._lock:
            if not self._free_slots or self._bytes_used + nbytes > self.max_bytes:
                return None
            slot_id = self._free_slots.pop(0)
            reclaim_ev = self._slot_reclaim_events.pop(slot_id, None)
            self._bytes_used += nbytes
            xfer = InFlightTransfer(ref_k=int(ref_k), slot_id=slot_id, nbytes=nbytes, readers_remaining=1, reclaim_event=reclaim_ev)
            self._active[ref_k] = xfer

        def _exec() -> None:
            xfer.worker_thread = threading.current_thread()
            try:
                ready_ev = None
                if self._is_cuda and self.copy_stream is not None:
                    ready_ev = torch.cuda.Event()
                    with torch.cuda.stream(self.copy_stream):
                        if xfer.reclaim_event is not None:
                            self.copy_stream.wait_event(xfer.reclaim_event)
                        xfer.start_ts = time.perf_counter()
                        copied = _copy_payload_to_device(
                            payload,
                            self.device,
                            non_blocking=True,
                            cancel_flag=xfer.cancel_event,
                            chunk_bytes=chunk_bytes,
                            pace_bw_gbps=pace_bw_gbps,
                            copy_lock=self._copy_lock,
                        )
                        ready_ev.record(self.copy_stream)
                    if not xfer.cancel_event.is_set() and copied is not None:
                        ready_ev.synchronize()
                else:
                    xfer.start_ts = time.perf_counter()
                    copied = _copy_payload_to_device(
                        payload,
                        self.device,
                        non_blocking=False,
                        cancel_flag=xfer.cancel_event,
                        chunk_bytes=chunk_bytes,
                        pace_bw_gbps=pace_bw_gbps,
                        copy_lock=self._copy_lock,
                    )
                end_now = time.perf_counter()
                with self._lock:
                    if xfer.cancel_event.is_set() or copied is None:
                        xfer.cancelled = True
                        xfer.state = "CANCELLED"
                        xfer.end_ts = end_now
                        self._release_locked(xfer)
                    else:
                        xfer.payload = copied
                        xfer.ready_event = ready_ev
                        xfer.state = "READY"
                        xfer.end_ts = end_now
            finally:
                xfer.done_event.set()

        if use_background_thread:
            threading.Thread(target=_exec, daemon=True).start()
        else:
            _exec()
        return xfer

    def _release_locked(self, xfer: InFlightTransfer, reclaim_ev: Any = None) -> None:
        if self._active.get(xfer.ref_k) is xfer:
            self._active.pop(xfer.ref_k, None)
            self._bytes_used = max(0, self._bytes_used - xfer.nbytes)
            if xfer.slot_id not in self._free_slots:
                self._free_slots.append(xfer.slot_id)
            if reclaim_ev is not None:
                self._slot_reclaim_events[xfer.slot_id] = reclaim_ev

    def acquire_ready(self, ref_k: int, *, wait_timeout_s: float = 10.0) -> Any | None:
        with self._lock:
            xfer = self._active.get(ref_k)
        if xfer is None or xfer.cancelled:
            return None
        if not xfer.done_event.is_set():
            xfer.done_event.wait(timeout=wait_timeout_s)
        with self._lock:
            if xfer.cancelled or xfer.state != "READY":
                return None
            return xfer.payload

    def release_reader(self, ref_k: int) -> None:
        with self._lock:
            xfer = self._active.get(ref_k)
            if xfer is None:
                return
            reclaim_ev = None
            if self._is_cuda:
                stream = torch.cuda.current_stream(self.device)
                reclaim_ev = torch.cuda.Event()
                reclaim_ev.record(stream)
            xfer.payload = None
            self._release_locked(xfer, reclaim_ev=reclaim_ev)


@dataclass
class KnapsackCandidate:
    ref_idx: int
    kv_bytes: int
    recompute_compute_saved_ms: float
    quality_risk_score: float = 0.0
    cache_hit: bool = True


class ThreeTierAsyncKVEngine:
    def __init__(self, *, l1_max_bytes: int, l2_max_bytes: int, l3_max_bytes: int, device: str, initial_bw_gbps: float, copy_lock: threading.Lock) -> None:
        self.l1 = L1HostPagedPool(max_bytes=l1_max_bytes)
        self.l2 = L2PinnedStagingPool(max_bytes=l2_max_bytes, use_cuda_pin=(torch.device(device).type == "cuda"))
        self.l3 = L3GpuBundleStaging(device=device, max_slots=6, max_bytes=l3_max_bytes, copy_lock=copy_lock)
        self.measured_bw_gbps = float(initial_bw_gbps)
        self._bw_lock = threading.Lock()

    def observe_bw(self, nbytes: int, elapsed_s: float) -> float:
        if nbytes <= 0 or elapsed_s <= 0:
            return self.measured_bw_gbps
        inst = (nbytes / elapsed_s) / 1e9
        with self._bw_lock:
            self.measured_bw_gbps = 0.5 * self.measured_bw_gbps + 0.5 * inst
            return self.measured_bw_gbps

    def schedule_knapsack(self, candidates: list[KnapsackCandidate], *, step_deadline_ms: float) -> tuple[list[int], list[int]]:
        eff_bw = max(1e-6, self.measured_bw_gbps * 0.92)
        eligible: list[tuple[float, KnapsackCandidate, float]] = []
        fallback: list[int] = []
        for c in candidates:
            xfer_ms = (c.kv_bytes / (eff_bw * 1e9)) * 1000.0
            score = c.recompute_compute_saved_ms / max(1, c.kv_bytes)
            if not c.cache_hit or c.recompute_compute_saved_ms <= 0:
                fallback.append(c.ref_idx)
            else:
                eligible.append((score, c, xfer_ms))
        eligible.sort(key=lambda item: (-item[0], item[1].kv_bytes, item[1].ref_idx))
        admitted: list[int] = []
        used_ms = 0.0
        for _, c, xfer_ms in eligible:
            if used_ms + xfer_ms <= step_deadline_ms:
                admitted.append(c.ref_idx)
                used_ms += xfer_ms
            else:
                fallback.append(c.ref_idx)
        admitted.sort()
        fallback.sort()
        return admitted, fallback


@dataclass
class SessionRefSpec:
    ref_sha256: str
    image: Image.Image
    role: str
    expected_remaining_uses: int


@dataclass
class SessionRoundTask:
    session_id: str
    tenant_id: str
    round_idx: int
    prompt: str
    refs: list[SessionRefSpec]
    height: int
    width: int


class _FairLock:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._waiters: deque[int] = deque()
        self._next_ticket = 0
        self._locked = False

    def __enter__(self) -> _FairLock:
        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._waiters.append(ticket)
            while self._locked or self._waiters[0] != ticket:
                self._cond.wait()
            self._waiters.popleft()
            self._locked = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._cond:
            self._locked = False
            self._cond.notify_all()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (len(s) - 1) * p
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _merged_interval_duration(intervals: list[tuple[float, float]]) -> float:
    valid = sorted((s, e) for s, e in intervals if e > s > 0.0)
    if not valid:
        return 0.0
    total = 0.0
    cs, ce = valid[0]
    for s, e in valid[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            total += ce - cs
            cs, ce = s, e
    return total + (ce - cs)


def build_flux2_two_session_trace(
    reg_cases: list[dict[str, Any]],
    *,
    num_rounds: int = 5,
    res: int = 512,
) -> list[list[SessionRoundTask]]:
    """Build 2-session x R-round trace mixing S1_session_anchor, S2_private, and S5_public at ``res``."""
    k3 = next((c for c in reg_cases if int(c["reference_count"]) == 3), reg_cases[-1])
    k2 = next((c for c in reg_cases if int(c["reference_count"]) == 2), reg_cases[0])

    def _load(rec: dict[str, Any]) -> tuple[Image.Image, str]:
        img = rec["image"]
        if res != 512:
            iw, ih = img.size
            scale = res / 512.0
            nw = max(32, round(iw * scale / 32) * 32)
            nh = max(32, round(ih * scale / 32) * 32)
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        return img, rgb_sha256(img)

    img_a0, sha_a0 = _load(k3["images"][0])
    img_a1, sha_a1 = _load(k3["images"][1])
    img_pub, sha_pub = _load(k3["images"][-1])
    img_b0, sha_b0 = _load(k2["images"][0])
    img_b1, sha_b1 = _load(k2["images"][1])

    pa = [k3["p1_prompt"], k3["s1_prompt"], k3["s2_prompt"], "Preserve all subject identities with soft studio rim light.", "Place the subjects cleanly under crisp morning sunlight."]
    pb = [k2["p1_prompt"], k2["s1_prompt"], k2["s2_prompt"], "Shift lighting to cool twilight with balanced contrast.", "Keep subjects unchanged in a warm wood-paneled studio."]

    sessions: list[list[SessionRoundTask]] = [[], []]
    for r in range(num_rounds):
        sessions[0].append(
            SessionRoundTask(
                session_id="worker_A",
                tenant_id="tenant_A",
                round_idx=r,
                prompt=pa[r % len(pa)],
                refs=[
                    SessionRefSpec(sha_a0, img_a0, "S1_session_anchor", max(1, num_rounds - r)),
                    SessionRefSpec(sha_a1 if r < 4 else sha_b1, img_a1 if r < 4 else img_b1, "S2_private", max(1, 4 - r)),
                    SessionRefSpec(sha_pub, img_pub, "S5_public", max(1, (num_rounds - r) * 2)),
                ],
                height=res,
                width=res,
            )
        )
        sessions[1].append(
            SessionRoundTask(
                session_id="worker_B",
                tenant_id="tenant_B",
                round_idx=r,
                prompt=pb[r % len(pb)],
                refs=[
                    SessionRefSpec(sha_b0, img_b0, "S1_session_anchor", max(1, num_rounds - r)),
                    SessionRefSpec(sha_b1 if r < 4 else sha_a1, img_b1 if r < 4 else img_a1, "S2_private", max(1, 4 - r)),
                    SessionRefSpec(sha_pub, img_pub, "S5_public", max(1, (num_rounds - r) * 2)),
                ],
                height=res,
                width=res,
            )
        )
    return sessions


def run_flux2_two_session_contention(
    pipe: Any,
    sessions: list[list[SessionRoundTask]],
    *,
    policy_name: str,
    bw_cap_gbps: float | None,
    unthrottled_bw_gbps: float,
    step_deadline_ms: float,
    payload_dtype: Literal["int8", "bf16"] = "int8",
    packed_int8: bool = False,
    reuse_steps: tuple[int, ...] = (2, 3),
    per_ref_compute_saved_ms: float = 135.0,
    device: str = "cuda:0",
    seed: int = 0,
    collect_images: bool = False,
) -> dict[str, Any]:
    """Run off-lock 2-session PCIe contention with selective Late23 INT8 capture & Triton-ready L2 staging."""
    assert policy_name in ("Native_NoCache", "Sync_Blocking_H2D", "WholeBundle_Fallback", "SCA_3Tier_Async_Knapsack")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    shared_copy_lock = threading.Lock()
    gpu_compute_lock = _FairLock()
    c1_cache = Flux2C1Cache()
    c1_lock = threading.Lock()
    eff_bw_init = float(bw_cap_gbps) if bw_cap_gbps is not None else float(unthrottled_bw_gbps)
    engine = ThreeTierAsyncKVEngine(
        l1_max_bytes=12 * 1024**3,
        l2_max_bytes=6 * 1024**3,
        l3_max_bytes=2 * 1024**3,
        device=device,
        initial_bw_gbps=eff_bw_init,
        copy_lock=shared_copy_lock,
    )

    request_records: list[dict[str, Any]] = []
    collected_images: dict[int, Image.Image] = {}
    per_ref_bytes_samples: list[int] = []
    total_h2d_s = 0.0
    total_blocking_h2d_s = 0.0
    eligible_cache_refs = 0
    admitted_refs_total = 0
    fallback_refs = 0
    stats_lock = threading.Lock()
    records_lock = threading.Lock()

    def _run_worker(tasks: list[SessionRoundTask]) -> None:
        nonlocal total_h2d_s, total_blocking_h2d_s, eligible_cache_refs, admitted_refs_total, fallback_refs
        for task in tasks:
            req_t0 = time.perf_counter()
            imgs = [r.image for r in task.refs]
            hashes = [r.ref_sha256 for r in task.refs]
            K = len(task.refs)

            if policy_name == "Native_NoCache":
                with gpu_compute_lock:
                    res = run_flux2_request(
                        pipe,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=task.prompt,
                        height=task.height,
                        width=task.width,
                        num_inference_steps=4,
                        seed=seed + task.round_idx,
                        supply_mode="native",
                    )
                if collect_images and task.session_id == "worker_A" and task.round_idx >= 1:
                    with records_lock:
                        collected_images[task.round_idx] = res["image"]
                with records_lock:
                    request_records.append(
                        {"session_id": task.session_id, "round_idx": task.round_idx, "latency_s": time.perf_counter() - req_t0}
                    )
                continue

            # L1 + L2 lookup OUTSIDE gpu_compute_lock
            keys = [
                L1CacheKey.build(
                    tenant_id=task.tenant_id,
                    ref_sha256=r.ref_sha256,
                    res_policy=str(task.height),
                    rope_mode=f"pre_rope_{payload_dtype}",
                    role=r.role,
                )
                for r in task.refs
            ]
            l2_bundles: dict[int, L2StagedBundle] = {}
            missing_refs: set[int] = set()
            for k, r in enumerate(task.refs):
                hit = engine.l1.get(keys[k], decrement_remaining_use=True, incoming_expected_uses=r.expected_remaining_uses)
                if hit is not None:
                    staged = engine.l2.get(keys[k]) or engine.l2.stage(keys[k], hit)
                    if staged is not None:
                        l2_bundles[k] = staged
                        with stats_lock:
                            per_ref_bytes_samples.append(staged.nbytes)
                        continue
                missing_refs.add(k)

            hit_indices = sorted(l2_bundles.keys())
            admitted: list[int] = []
            fallback: list[int] = []
            req_h2d_s = 0.0
            req_blocking_h2d_s = 0.0
            cap_bank_out: Flux2PreRopeStepBank | None = None

            with gpu_compute_lock:
                if hit_indices:
                    with stats_lock:
                        eligible_cache_refs += len(hit_indices)
                    if policy_name == "Sync_Blocking_H2D":
                        admitted = list(hit_indices)
                    elif policy_name == "WholeBundle_Fallback":
                        tot_b = sum(l2_bundles[k].nbytes for k in hit_indices)
                        est_ms = (tot_b / (max(1e-6, engine.measured_bw_gbps) * 1e9)) * 1000.0
                        if est_ms <= step_deadline_ms:
                            admitted = list(hit_indices)
                        else:
                            fallback = list(hit_indices)
                    else:
                        cands = [
                            KnapsackCandidate(
                                ref_idx=k,
                                kv_bytes=l2_bundles[k].nbytes,
                                recompute_compute_saved_ms=per_ref_compute_saved_ms,
                            )
                            for k in hit_indices
                        ]
                        admitted, fallback = engine.schedule_knapsack(cands, step_deadline_ms=step_deadline_ms)

                with stats_lock:
                    admitted_refs_total += len(admitted)
                    fallback_refs += len(fallback)

                cross_bank_gpu = Flux2PreRopeStepBank(payload_dtype=payload_dtype, keep_on_device=True)
                plans = {
                    k: SCARefPlan(
                        ref_idx=k,
                        ref_sha256=hashes[k],
                        reuse_steps=reuse_steps if k in admitted else (),
                        role=task.refs[k].role,
                        expected_remaining_uses=task.refs[k].expected_remaining_uses,
                    )
                    for k in range(K)
                }

                if policy_name == "Sync_Blocking_H2D" and admitted:
                    ht0 = time.perf_counter()
                    copied_b = 0
                    for k in admitted:
                        lid = (0 if task.session_id == "worker_A" else 100) + k
                        xfer = engine.l3.start_async_transfer(
                            ref_k=lid,
                            payload=l2_bundles[k].payload,
                            nbytes=l2_bundles[k].nbytes,
                            pace_bw_gbps=bw_cap_gbps,
                            use_background_thread=False,
                        )
                        if xfer is not None:
                            pl = engine.l3.acquire_ready(lid)
                            if pl is not None:
                                cross_bank_gpu.merge_ref_bundle(k, pl)
                                copied_b += l2_bundles[k].nbytes
                    if torch.cuda.is_available():
                        torch.cuda.synchronize(device)
                    req_h2d_s = time.perf_counter() - ht0
                    req_blocking_h2d_s = req_h2d_s
                    if copied_b > 0 and req_h2d_s > 0:
                        engine.observe_bw(copied_b, req_h2d_s)
                    with c1_lock:
                        c1_ref = c1_cache
                    res = run_flux2_request(
                        pipe,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=task.prompt,
                        height=task.height,
                        width=task.width,
                        num_inference_steps=4,
                        seed=seed + task.round_idx,
                        use_c1_cache=True,
                        c1_cache=c1_ref,
                        plans=plans,
                        supply_mode="resident",
                        cross_bank=cross_bank_gpu,
                        capture_steps=reuse_steps if missing_refs else None,
                        capture_dtype=payload_dtype,
                        capture_target_refs=missing_refs,
                        packed_int8=bool(packed_int8),
                    )
                    for k in admitted:
                        engine.l3.release_reader((0 if task.session_id == "worker_A" else 100) + k)
                else:
                    # Start background L3 async H2D right before frontend + Steps 0..1 compute (true overlap!)
                    xfers: list[tuple[int, int, InFlightTransfer]] = []
                    for k in admitted:
                        lid = (0 if task.session_id == "worker_A" else 100) + k
                        xfer = engine.l3.start_async_transfer(
                            ref_k=lid,
                            payload=l2_bundles[k].payload,
                            nbytes=l2_bundles[k].nbytes,
                            pace_bw_gbps=bw_cap_gbps,
                            use_background_thread=True,
                        )
                        if xfer is not None:
                            xfers.append((k, lid, xfer))

                    first_reuse_step = min(reuse_steps) if reuse_steps else 0
                    wait_box = [0.0]
                    synced_flag = [False]

                    def _pre_step(step_i: int, step_plans: dict[int, SCARefPlan], bank_ref: Flux2PreRopeStepBank, res_bank: dict[tuple[int, int, int], Any]) -> None:
                        if step_i == first_reuse_step and xfers and not synced_flag[0]:
                            synced_flag[0] = True
                            not_ready = [
                                x for _, _, x in xfers
                                if (not x.done_event.is_set()) or (x.ready_event is not None and not x.ready_event.query())
                            ]
                            if not_ready:
                                wt0 = time.perf_counter()
                                for x in not_ready:
                                    x.done_event.wait(timeout=10.0)
                                    if x.ready_event is not None and not x.cancelled:
                                        x.ready_event.synchronize()
                                wait_box[0] = time.perf_counter() - wt0
                            for k, lid, _ in xfers:
                                pl = engine.l3.acquire_ready(lid, wait_timeout_s=10.0)
                                if pl is not None:
                                    bank_ref.merge_ref_bundle(k, pl)
                                    for s_idx, layer_dict in pl.get("steps", {}).items():
                                        for l_idx, val in layer_dict.items():
                                            res_bank[(int(s_idx), int(l_idx), int(k))] = val
                                else:
                                    step_plans[k].reuse_steps = ()

                    with c1_lock:
                        c1_ref = c1_cache
                    res = run_flux2_request(
                        pipe,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=task.prompt,
                        height=task.height,
                        width=task.width,
                        num_inference_steps=4,
                        seed=seed + task.round_idx,
                        use_c1_cache=True,
                        c1_cache=c1_ref,
                        plans=plans,
                        supply_mode="resident" if admitted else "native",
                        cross_bank=cross_bank_gpu if admitted else None,
                        capture_steps=reuse_steps if missing_refs else None,
                        capture_dtype=payload_dtype,
                        capture_target_refs=missing_refs,
                        packed_int8=bool(packed_int8),
                        pre_step_hook=_pre_step if admitted else None,
                    )
                    req_blocking_h2d_s = wait_box[0] if xfers else 0.0
                    done_xfers = [x for _, _, x in xfers if not x.cancelled and x.end_ts > x.start_ts]
                    req_h2d_s = _merged_interval_duration([(x.start_ts, x.end_ts) for x in done_xfers])
                    done_b = sum(x.nbytes for x in done_xfers)
                    if done_b > 0 and req_h2d_s > 0:
                        engine.observe_bw(done_b, req_h2d_s)
                    for _, lid, _ in xfers:
                        engine.l3.release_reader(lid)
                cap_bank_out = res.pop("capture_bank", None)
                cross_bank_gpu.clear()

            # OFFLOADED OUTSIDE gpu_compute_lock: commit newly captured Late23 bundles into L1+L2
            if cap_bank_out is not None:
                for k in missing_refs:
                    bundle = cap_bank_out.extract_ref_bundle(k, steps=reuse_steps)
                    nb = int(bundle["nbytes"])
                    if nb > 0:
                        with stats_lock:
                            per_ref_bytes_samples.append(nb)
                        engine.l1.put(
                            keys[k],
                            bundle,
                            nbytes=nb,
                            role=task.refs[k].role,
                            expected_remaining_uses=task.refs[k].expected_remaining_uses,
                            compute_saved_ms=per_ref_compute_saved_ms,
                        )
                        engine.l2.stage(keys[k], bundle, nbytes=nb)
                cap_bank_out.clear()

            if collect_images and task.session_id == "worker_A" and task.round_idx >= 1:
                with records_lock:
                    collected_images[task.round_idx] = res["image"]

            with stats_lock:
                total_h2d_s += req_h2d_s
                total_blocking_h2d_s += req_blocking_h2d_s
            with records_lock:
                request_records.append(
                    {
                        "session_id": task.session_id,
                        "round_idx": task.round_idx,
                        "latency_s": time.perf_counter() - req_t0,
                        "admitted_refs": len(admitted),
                        "fallback_refs": len(fallback),
                        "h2d_s": req_h2d_s,
                        "blocking_h2d_s": req_blocking_h2d_s,
                    }
                )

    t_wall0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f in [pool.submit(_run_worker, sess) for sess in sessions]:
                f.result()
        total_wall_s = time.perf_counter() - t_wall0
        lats = [r["latency_s"] for r in request_records]
        l1_stats = engine.l1.stats()
        overlap_eff = (
            0.0
            if policy_name == "Sync_Blocking_H2D"
            else (min(1.0, max(0.0, (total_h2d_s - total_blocking_h2d_s) / total_h2d_s)) if total_h2d_s > 0 else 0.0)
        )
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0**2)) if torch.cuda.is_available() else 0.0
        bytes_per_ref = int(round(statistics.mean(per_ref_bytes_samples))) if per_ref_bytes_samples else 0
    finally:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    out: dict[str, Any] = {
        "policy": policy_name,
        "payload_dtype": payload_dtype,
        "bw_cap_gbps": bw_cap_gbps,
        "effective_bw_label": f"{bw_cap_gbps:.1f} GB/s" if bw_cap_gbps is not None else f"unthrottled ({unthrottled_bw_gbps:.2f} GB/s)",
        "total_requests": len(request_records),
        "total_wall_s": total_wall_s,
        "throughput_req_s": len(request_records) / max(1e-9, total_wall_s),
        "mean_latency_s": float(statistics.mean(lats)),
        "p50_latency_s": _percentile(lats, 0.50),
        "p95_latency_s": _percentile(lats, 0.95),
        "total_h2d_s": total_h2d_s,
        "total_blocking_h2d_s": total_blocking_h2d_s,
        "h2d_overlap_efficiency": overlap_eff,
        "total_bytes_per_ref": bytes_per_ref,
        "host_ram_hit_rate": l1_stats["hit_rate"],
        "eligible_cache_refs": eligible_cache_refs,
        "admitted_refs_total": admitted_refs_total,
        "fallback_refs": fallback_refs,
        "fallback_rate": (fallback_refs / eligible_cache_refs) if eligible_cache_refs > 0 else 0.0,
        "peak_vram_mib": peak_vram_mib,
    }
    if collect_images:
        out["_collected_images"] = collected_images
    return out
