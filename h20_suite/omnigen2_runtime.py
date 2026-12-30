# SPDX-License-Identifier: Apache-2.0
"""Zero-offload OmniGen2 runtime: Pre-RoPE GQA SCA, 3-tier async INT8 supply, and naive external baselines."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .env_paths import verify_zero_offload
from .fused_int8_rope import (
    BoundedPinnedRingBuffer,
    LastReaderSlotPool,
    PreRopeInt8KV,
    copy_int8_kv_to_host_async,
    copy_tensor_to_host_async,
    dequantize_grouped_int8,
    encode_pre_rope_grouped_int8,
    freqs_cis_to_cos_sin,
    triton_available,
    triton_bf16_rope_k_and_v_scatter,
    triton_int8_dequant_rope_k_and_v_scatter,
)
from .metrics import rgb_sha256
from .noisy_ffn_skip import (
    LateCFGExtrapolationConfig,
    LateCFGExtrapolationState,
    WholeSiteNoisyFFNController,
)
from .naive_baselines import (
    DBCacheBranchState,
    DBCacheConfig,
    DBCacheStats,
    RegionEConfig,
    ToCaBranchState,
    ToCaConfig,
    ToCaStats,
    _should_compute_dbcache,
    multiref_region_partition,
)
from .online_selector import (
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineDecision,
    OnlineSelectorConfig,
    apply_structural_guard_to_decision,
    compute_bank_version,
    evaluate_structural_guard,
    resolve_per_ref_aging_params,
)
from .qwen_runtime import ArmSchedule, QwenZeroDriftFrontendCache, install_vit_cache_hook
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, TeaCacheBranchState, TeaCacheStats, _should_compute_teacache

OMNIGEN2_NUM_STEPS = 28
OMNIGEN2_CFG_BRANCHES = 2  # ref-bearing branches per step: 0=cond(text+refs), 1=img_uncond(neg+refs)
OMNIGEN2_TOTAL_REF_CALLS = OMNIGEN2_NUM_STEPS * OMNIGEN2_CFG_BRANCHES
OMNIGEN2_GROUP_SIZE = 30  # head_dim=120 => 4 groups of 30
OMNIGEN2_PROBE_STEP = 7
OMNIGEN2_PROBE_LAYERS: tuple[int, ...] = (0, 10, 20, 30)
OMNIGEN2_WITHIN_ANCHOR_STEP = 13
OMNIGEN2_LATE50_START_STEP = 14
OMNIGEN2_LATE25_START_STEP = 21
OMNIGEN2_LATE50_CALLS: tuple[int, ...] = tuple(
    s * OMNIGEN2_CFG_BRANCHES + b
    for s in range(OMNIGEN2_LATE50_START_STEP, OMNIGEN2_NUM_STEPS)
    for b in range(OMNIGEN2_CFG_BRANCHES)
)
OMNIGEN2_LATE25_CALLS: tuple[int, ...] = tuple(
    s * OMNIGEN2_CFG_BRANCHES + b
    for s in range(OMNIGEN2_LATE25_START_STEP, OMNIGEN2_NUM_STEPS)
    for b in range(OMNIGEN2_CFG_BRANCHES)
)

OMNIGEN2_SYSTEM_PROMPT = "You are a helpful assistant that generates high-quality images based on user instructions."
OMNIGEN2_DEFAULT_NEG_PROMPT = (
    "(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, "
    "mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy drawing, "
    "broken legs censor, censored, censor_bar"
)

_MOD_CACHE: dict[tuple[str, str], Any] = {}


def load_omnigen2_custom_modules(model_path: str | Path) -> tuple[Any, Any]:
    """Import OmniGen2Transformer2DModel and FlowMatchEulerDiscreteScheduler directly from model dir."""
    root = Path(model_path).expanduser().resolve()
    t_path = root / "transformer" / "transformer_omnigen2.py"
    s_path = root / "scheduler" / "scheduling_flow_match_euler_discrete.py"
    if not t_path.is_file():
        raise FileNotFoundError(f"Missing OmniGen2 transformer module: {t_path}")
    if not s_path.is_file():
        raise FileNotFoundError(f"Missing OmniGen2 scheduler module: {s_path}")

    def _import(path: Path, name: str) -> Any:
        key = (name, str(path))
        if key in _MOD_CACHE:
            return _MOD_CACHE[key]
        if name in sys.modules:
            _MOD_CACHE[key] = sys.modules[name]
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module spec from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MOD_CACHE[key] = mod
        return mod

    tr_mod = _import(t_path, "_h20_omnigen2_transformer")
    sc_mod = _import(s_path, "_h20_omnigen2_scheduler")
    return tr_mod, sc_mod


@dataclass
class OmniGen2Bundle:
    transformer: Any
    vae: Any
    mllm: Any
    processor: Any
    scheduler: Any
    freqs_cis: list[torch.Tensor]
    device: torch.device
    transformer_mod: Any

    @property
    def _execution_device(self) -> torch.device:
        return self.device


def load_omnigen2_pipeline(model_path: str | Path, device: str = "cuda:0") -> tuple[OmniGen2Bundle, dict[str, Any]]:
    """Load standalone OmniGen2 completely resident in GPU VRAM (zero offload hooks)."""
    from diffusers import AutoencoderKL
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

    root = Path(model_path).expanduser().resolve()
    tr_mod, sc_mod = load_omnigen2_custom_modules(root)

    t0 = time.perf_counter()
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    transformer = (
        tr_mod.OmniGen2Transformer2DModel.from_pretrained(
            str(root / "transformer"), torch_dtype=torch.bfloat16, local_files_only=True
        )
        .to(dev)
        .eval()
    )
    vae = AutoencoderKL.from_pretrained(
        str(root / "vae"), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    mllm = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(root / "mllm"), torch_dtype=torch.bfloat16, local_files_only=True
        )
        .to(dev)
        .eval()
    )
    processor = Qwen2_5_VLProcessor.from_pretrained(str(root / "processor"), local_files_only=True)
    scheduler = sc_mod.FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(root / "scheduler"), local_files_only=True
    )
    freqs_cis = tr_mod.OmniGen2RotaryPosEmbed.get_freqs_cis(
        tuple(transformer.config.axes_dim_rope),
        tuple(transformer.config.axes_lens),
        theta=10000,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t0
    bundle = OmniGen2Bundle(
        transformer=transformer,
        vae=vae,
        mllm=mllm,
        processor=processor,
        scheduler=scheduler,
        freqs_cis=freqs_cis,
        device=dev,
        transformer_mod=tr_mod,
    )
    offload_check = verify_zero_offload(bundle, components=("vae", "mllm", "transformer"))
    static_alloc_mib = float(torch.cuda.memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    return bundle, {
        "model_path": str(root),
        "device": str(dev),
        "load_s": load_s,
        "static_alloc_mib": static_alloc_mib,
        **offload_check,
    }


# ---------------------------------------------------------------------------
# Schedule Builder & Bank Containers
# ---------------------------------------------------------------------------


def build_omnigen2_schedule(
    arm_name: str,
    n_refs: int,
    *,
    steps: int = OMNIGEN2_NUM_STEPS,
    branches: int = OMNIGEN2_CFG_BRANCHES,
    per_ref_reuse_calls: dict[int, frozenset[int]] | None = None,
    retire_steps_by_ref: dict[int, int] | None = None,
) -> ArmSchedule:
    if n_refs < 1:
        raise ValueError(f"Expected n_refs >= 1, got {n_refs}")
    actions: list[list[list[str]]] = [
        [["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)
    ]
    bank_source = "none"
    late50_s = OMNIGEN2_LATE50_START_STEP if steps == OMNIGEN2_NUM_STEPS else max(1, steps // 2)
    late25_s = OMNIGEN2_LATE25_START_STEP if steps == OMNIGEN2_NUM_STEPS else max(1, (3 * steps) // 4)
    within_anc = OMNIGEN2_WITHIN_ANCHOR_STEP if steps == OMNIGEN2_NUM_STEPS else max(0, late50_s - 1)

    if arm_name == "Native":
        pass
    elif arm_name == "Within-Late50":
        for s in range(late50_s, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "within"
                    origins[s][b][k] = min(within_anc, s - 1) if s > 0 else 0
    elif arm_name in ("Cross-SameStep-Late50", "Cross-WholeBundle"):
        bank_source = "same_asset"
        for s in range(late50_s, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
    elif arm_name == "Cross-SameStep-Late25":
        bank_source = "same_asset"
        for s in range(late25_s, steps):
            for b in range(branches):
                for k in range(n_refs):
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
    elif arm_name == "Online-PerRef":
        if per_ref_reuse_calls:
            bank_source = "same_asset"
            for k, call_set in per_ref_reuse_calls.items():
                if not (0 <= k < n_refs):
                    continue
                for c_idx in call_set:
                    s = c_idx // branches
                    b = c_idx % branches
                    if 0 <= s < steps and 0 <= b < branches:
                        actions[s][b][k] = "cross"
                        origins[s][b][k] = s
    else:
        raise ValueError(f"Unknown OmniGen2 schedule arm={arm_name!r}")

    ret_items: tuple[tuple[int, int], ...] = ()
    if retire_steps_by_ref:
        ret_items = tuple(sorted((int(k), int(v)) for k, v in retire_steps_by_ref.items() if 0 <= int(k) < n_refs))

    return ArmSchedule(
        name=arm_name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source=bank_source,
        retire_steps_by_ref=ret_items,
    )


def build_3way_omnigen2_schedule(
    name: str,
    n_refs: int,
    ref_actions: tuple[str, ...] | list[str],
    *,
    start_step: int = OMNIGEN2_LATE50_START_STEP,
    within_anchor_step: int = OMNIGEN2_WITHIN_ANCHOR_STEP,
    steps: int = OMNIGEN2_NUM_STEPS,
    branches: int = OMNIGEN2_CFG_BRANCHES,
) -> ArmSchedule:
    """Build an explicit per-ref 3-source (cross | within | fresh) OmniGen2 schedule."""
    if len(ref_actions) != int(n_refs):
        raise ValueError(f"Expected {n_refs} ref_actions, got {len(ref_actions)}")
    for act in ref_actions:
        if act not in ("cross", "within", "fresh"):
            raise ValueError(f"Unsupported 3-way ref action: {act!r}")
    actions = [[["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)]
    origins: list[list[list[int | None]]] = [[[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)]
    eff_start = max(0, min(int(start_step), steps))
    eff_anc = max(0, min(int(within_anchor_step), max(0, eff_start - 1)))
    has_cross = False
    for s in range(eff_start, steps):
        for b in range(branches):
            for k, act in enumerate(ref_actions):
                if act == "cross":
                    has_cross = True
                    actions[s][b][k] = "cross"
                    origins[s][b][k] = s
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


def build_aging_handoff_omnigen2_schedule(
    name: str,
    n_refs: int,
    *,
    start_step: int = OMNIGEN2_LATE50_START_STEP,
    within_anchor_step: int = OMNIGEN2_WITHIN_ANCHOR_STEP,
    handoff_age_by_ref: tuple[int | None, ...] | list[int | None],
    refresh_steps: tuple[int, ...] = (),
    steps: int = OMNIGEN2_NUM_STEPS,
    branches: int = OMNIGEN2_CFG_BRANCHES,
    anchor_step_stride: int = 1,
) -> ArmSchedule:
    """Build per-ref aging within->cross handoff OmniGen2 schedule with optional refresh resets."""
    n_refs_i = int(n_refs)
    if len(handoff_age_by_ref) != n_refs_i:
        raise ValueError(f"Expected {n_refs_i} handoff_age_by_ref entries, got {len(handoff_age_by_ref)}")
    eff_stride = int(anchor_step_stride)
    if eff_stride < 1:
        raise ValueError(f"anchor_step_stride must be >= 1, got {anchor_step_stride}")

    actions = [[["fresh" for _ in range(n_refs_i)] for _ in range(branches)] for _ in range(steps)]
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


def mutate_omnigen2_schedule_from_decision(
    base_schedule: ArmSchedule,
    decision: OnlineDecision,
    cfg: OnlineSelectorConfig,
) -> ArmSchedule:
    """Apply live probe decision from probe_step onto the remaining OmniGen2 denoising steps."""
    if decision.fallback_mode == "full_fresh" or not decision.reuse_refs:
        return base_schedule
    steps, branches, n_refs = base_schedule.steps, base_schedule.branches, base_schedule.n_refs
    actions = [[list(r) for r in sr] for sr in base_schedule.actions]
    origins = [[list(r) for r in sr] for sr in base_schedule.origins]

    refresh_steps = tuple(
        sorted({int(r) for r in (getattr(cfg, "refresh_steps", ()) or ()) if 0 <= int(r) < steps})
    )
    refresh_set = set(refresh_steps)
    h_age = max(0, int(getattr(cfg, "handoff_age", 0) or 0))
    stride = max(1, int(getattr(cfg, "anchor_step_stride", 1)))
    has_cross = False
    has_within = False

    if cfg.mode == "cross":
        late25_s = OMNIGEN2_LATE25_START_STEP if steps == OMNIGEN2_NUM_STEPS else max(int(cfg.probe_step) + 1, (3 * steps) // 4)
        start_step_by_ref, handoff_age_by_ref = resolve_per_ref_aging_params(decision, cfg, n_refs)
        for raw_k in decision.reuse_refs:
            k = int(raw_k)
            if not (0 <= k < n_refs):
                continue
            if decision.fallback_mode == "late25":
                start_s_k = max(int(cfg.probe_step) + 1, late25_s)
            else:
                start_s_k = max(int(cfg.probe_step) + 1, int(start_step_by_ref.get(k, cfg.reuse_start_cross)))
            start_s_k = max(0, min(start_s_k, steps))
            h_k = max(0, int(handoff_age_by_ref.get(k, h_age)))
            cur_anchor_k = max(0, start_s_k - 1)
            for s in range(start_s_k, steps):
                if s in refresh_set:
                    for b in range(branches):
                        actions[s][b][k] = "fresh"
                        origins[s][b][k] = None
                    cur_anchor_k = s
                    continue
                age = s - cur_anchor_k
                if h_k > 0 and cur_anchor_k >= int(cfg.probe_step) and 1 <= age <= h_k:
                    has_within = True
                    for b in range(branches):
                        actions[s][b][k] = "within"
                        origins[s][b][k] = cur_anchor_k
                else:
                    has_cross = True
                    orig_s = s if stride == 1 else (start_s_k + ((s - start_s_k) // stride) * stride)
                    for b in range(branches):
                        actions[s][b][k] = "cross"
                        origins[s][b][k] = orig_s
    else:
        anc_s = int(cfg.within_anchor_step)
        cur_anchor = anc_s
        for s in range(anc_s + 1, steps):
            if s in refresh_set:
                for b in range(branches):
                    for raw_k in decision.reuse_refs:
                        k = int(raw_k)
                        if 0 <= k < n_refs:
                            actions[s][b][k] = "fresh"
                            origins[s][b][k] = None
                cur_anchor = s
                continue
            has_within = True
            for b in range(branches):
                for raw_k in decision.reuse_refs:
                    k = int(raw_k)
                    if 0 <= k < n_refs:
                        actions[s][b][k] = "within"
                        origins[s][b][k] = cur_anchor

    bank_source = (
        "same_asset"
        if (cfg.mode == "cross" and (has_cross or (h_age == 0 and not has_within)))
        else "none"
    )
    return ArmSchedule(
        name=f"{base_schedule.name}+{cfg.mode}_{decision.fallback_mode}",
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source=bank_source,
        recompute_layers=base_schedule.recompute_layers,
        retire_steps_by_ref=base_schedule.retire_steps_by_ref,
    )


@dataclass
class PreRopeOmniGen2KVBank:
    """Host-RAM (or GPU within-round) Pre-RoPE GQA K/V bank keyed by ``(call, layer, ref_k)``."""

    payload_dtype: Literal["bf16", "int8"] = "int8"
    group_size: int = OMNIGEN2_GROUP_SIZE
    pin_memory: bool = True
    packed_int8: bool = False
    keep_on_device: bool = False
    group_sizes: list[int] | None = None  # [n_out, ref_0, ..., ref_{K-1}]
    n_layers: int = 32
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
        if copy_stream is not None:
            t0 = time.perf_counter()
            copy_stream.synchronize()
            self.d2h_seconds += time.perf_counter() - t0

    def to_int8_copy(
        self,
        *,
        group_size: int = OMNIGEN2_GROUP_SIZE,
        pin_memory: bool = True,
        packed: bool = False,
    ) -> PreRopeOmniGen2KVBank:
        if self.payload_dtype == "int8" and (not packed or all(getattr(v, "is_packed", False) for v in self.entries.values())):
            return self
        use_pin = bool(pin_memory and torch.cuda.is_available())
        out = PreRopeOmniGen2KVBank(
            payload_dtype="int8",
            group_size=group_size,
            pin_memory=use_pin,
            packed_int8=bool(packed),
            group_sizes=list(self.group_sizes) if self.group_sizes is not None else None,
            n_layers=self.n_layers,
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


def _sanitize_omnigen2_decision_against_bank(
    decision: OnlineDecision,
    cross_bank: PreRopeOmniGen2KVBank | None,
    ref_tokens: list[int],
    mode: str,
    *,
    current_hashes: list[str] | tuple[str, ...] | None = None,
    guard_policy: Literal["off", "slot_identity", "slot_and_drop", "strict_set"] = "slot_and_drop",
) -> OnlineDecision:
    if mode != "cross":
        return decision
    bank_ref_lens: dict[int, int] = {}
    if cross_bank is not None and cross_bank.entries:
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


# ---------------------------------------------------------------------------
# Zero-Drift C1 (VAE Ref Latent) & C2 (MLLM ViT) Frontend Cache
# ---------------------------------------------------------------------------


class OmniGen2ZeroDriftFrontendCache:
    """Lossless C1 (VAE ref latent) and delegated QwenZeroDriftFrontendCache C2 (ViT) cache."""

    def __init__(self) -> None:
        self.c1_vae: dict[tuple[str, int, int], torch.Tensor] = {}
        self._vit_delegate = QwenZeroDriftFrontendCache()
        self._neg_embeds: dict[str, torch.Tensor] = {}
        self.c1_hits = 0
        self.c1_misses = 0

    @property
    def c2_vit(self) -> dict[Any, torch.Tensor]:
        return self._vit_delegate._vit

    @property
    def c2_hits(self) -> int:
        return self._vit_delegate.vit_hits

    @property
    def c2_misses(self) -> int:
        return self._vit_delegate.vit_misses

    def reset_stats(self) -> None:
        self.c1_hits = 0
        self.c1_misses = 0
        self._vit_delegate.reset_stats()

    def stats(self) -> dict[str, Any]:
        c1_tot = self.c1_hits + self.c1_misses
        v_stats = self._vit_delegate.stats()
        return {
            "c1_entries": len(self.c1_vae),
            "c1_hits": self.c1_hits,
            "c1_misses": self.c1_misses,
            "c1_hit_rate": self.c1_hits / c1_tot if c1_tot else 0.0,
            "c2_entries": int(v_stats["vit_entries"]),
            "c2_hits": int(v_stats["vit_hits"]),
            "c2_misses": int(v_stats["vit_misses"]),
            "c2_hit_rate": float(v_stats["vit_hit_rate"]),
        }

    def c2_vit_rate(self) -> float:
        return float(self._vit_delegate.stats()["vit_hit_rate"])


# ---------------------------------------------------------------------------
# Exact Analytic Whole-Denoising MAC Counter (32 Joint + 2 Refiner Layers)
# ---------------------------------------------------------------------------


def per_ref_omnigen2_call_macs(
    model: Any,
    *,
    n_text: int,
    n_noisy: int,
    ref_tokens: list[int],
    fresh_refs: tuple[int, ...] | list[int],
    retired_refs: tuple[int, ...] | list[int] = (),
    batch: int = 1,
    has_refs: bool = True,
) -> dict[str, int]:
    """Compute exact single-branch MACs for OmniGen2 (2 context + 2 noise/refiner + 32 joint layers)."""
    hidden = int(model.config.hidden_size)
    q_heads = int(model.config.num_attention_heads)
    kv_heads = int(model.config.num_kv_heads)
    head_dim = hidden // q_heads
    n_layers = len(model.layers)
    n_refiner = len(model.ref_image_refiner)

    # SwiGLU hidden dim inside LuminaFeedForward
    mult_of = int(getattr(model.config, "multiple_of", 256))
    ffn_mult = getattr(model.config, "ffn_dim_multiplier", None)
    inner_ffn = int(ffn_mult * (4 * hidden)) if ffn_mult is not None else 4 * hidden
    inner_ffn = mult_of * ((inner_ffn + mult_of - 1) // mult_of)

    kv_proj_dim = kv_heads * head_dim

    def _block_linear_per_tok() -> int:
        # to_q (H->H) + to_k (H->kv_d) + to_v (H->kv_d) + to_out (H->H) + SwiGLU (l1+l2+l3 = 3*H*inner_ffn)
        return (2 * hidden * hidden + 2 * hidden * kv_proj_dim) + (3 * hidden * inner_ffn)

    per_tok_blk = _block_linear_per_tok()
    kv_refs = [k for k in range(len(ref_tokens)) if has_refs and k not in set(retired_refs)]
    fresh_set = set(int(k) for k in fresh_refs) if has_refs else set()

    # Refiners (context_refiner + noise_refiner + ref_image_refiner)
    ctx_lin = n_refiner * int(n_text) * per_tok_blk
    ctx_attn = n_refiner * 2 * int(n_text) * int(n_text) * (q_heads * head_dim)
    noi_lin = n_refiner * int(n_noisy) * per_tok_blk
    noi_attn = n_refiner * 2 * int(n_noisy) * int(n_noisy) * (q_heads * head_dim)
    ref_lin = 0
    ref_attn = 0
    if has_refs:
        for k in fresh_set:
            if 0 <= k < len(ref_tokens):
                rtok = int(ref_tokens[k])
                ref_lin += n_refiner * rtok * per_tok_blk
                ref_attn += n_refiner * 2 * rtok * rtok * (q_heads * head_dim)

    active_ref_tok = sum(int(ref_tokens[k]) for k in fresh_set if 0 <= k < len(ref_tokens))
    kv_ref_tok = sum(int(ref_tokens[k]) for k in kv_refs)
    seq_q = int(n_text) + int(n_noisy) + active_ref_tok
    seq_k = int(n_text) + int(n_noisy) + kv_ref_tok

    joint_lin = n_layers * seq_q * per_tok_blk
    joint_attn = n_layers * 2 * seq_q * seq_k * (q_heads * head_dim)

    tot_lin = int(batch) * (ctx_lin + noi_lin + ref_lin + joint_lin)
    tot_attn = int(batch) * (ctx_attn + noi_attn + ref_attn + joint_attn)
    per_layer_joint = int(batch) * (seq_q * per_tok_blk + 2 * seq_q * seq_k * (q_heads * head_dim))
    return {
        "linear": tot_lin,
        "attention": tot_attn,
        "total": tot_lin + tot_attn,
        "per_joint_layer": per_layer_joint,
    }


# ---------------------------------------------------------------------------
# Pre-RoPE GQA SCA Execution Context & Block Assembly
# ---------------------------------------------------------------------------


class _OmniGen2RunCtx:
    def __init__(
        self,
        *,
        schedule: ArmSchedule,
        supply_mode: str,
        cross_bank: PreRopeOmniGen2KVBank | None,
        capture_bank: PreRopeOmniGen2KVBank | None,
        capture_calls: frozenset[int],
        use_triton: bool,
        packed_int8: bool,
        capture_sketch_bank: GpuSketchBank | None = None,
        online_observer: GpuOnlineDriftObserver | None = None,
        proactive_within_capture_steps: frozenset[int] = frozenset(),
        noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
        resident_gpu_bank: dict[tuple[int, int, int], Any] | None = None,
        ring_buf: BoundedPinnedRingBuffer | None = None,
        slot_pool: LastReaderSlotPool | None = None,
        capture_stream: Any = None,
        q_heads: int = 21,
        kv_heads: int = 7,
        head_dim: int = 120,
        group_size: int = OMNIGEN2_GROUP_SIZE,
    ) -> None:
        self.schedule = schedule
        self.supply_mode = supply_mode
        self.cross_bank = cross_bank
        self.capture_bank = capture_bank
        self.capture_calls = capture_calls
        self.within_bank = PreRopeOmniGen2KVBank(
            payload_dtype="bf16", keep_on_device=True, group_size=group_size
        )
        self.resident_gpu_bank = resident_gpu_bank if resident_gpu_bank is not None else {}
        self.ring_buf = ring_buf
        self.slot_pool = slot_pool
        self.capture_stream = capture_stream
        self.use_triton = use_triton
        self.packed_int8 = bool(packed_int8)
        self.capture_sketch_bank = capture_sketch_bank
        self.online_observer = online_observer
        self.proactive_within_capture_steps = frozenset(int(s) for s in proactive_within_capture_steps)
        self.noisy_ffn_ctrl = noisy_ffn_ctrl
        self.ffn_row_macs_by_layer: dict[int, int] = {}
        self.cur_sigma: float = 0.0
        self.actual_within_anchor_captures_set: set[tuple[int, int, int]] = set()
        self.actual_within_origins_read: set[int] = set()
        self.actual_cross_origins_read: set[int] = set()
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.group_size = int(group_size)

        self.call = -1  # ref-bearing call counter (0..99)
        self.ref_tokens: list[int] = []
        self.n_text = 0
        self.n_noisy = 0
        self.total_seq = 0
        self.mac_cache: dict[tuple[bool, int, int, tuple[int, ...], tuple[int, ...]], dict[str, int]] = {}
        self.theoretical_native = 0
        self.theoretical_method = 0
        self.h2d_bytes = 0
        self.h2d_sync_wait_s = 0.0

        # Per-forward geometry initialized in custom transformer forward / first layer
        self.cap_len = 0
        self.img_len = 0
        self.ref_spans: list[tuple[int, int]] = []  # full joint-seq spans [(start, end), ...] per ref
        self.active_spans: list[tuple[str, int, int, int]] = []  # (kind, id, active_s, active_e)
        self.cos_full: torch.Tensor | None = None
        self.sin_full: torch.Tensor | None = None
        self.rot_cache: dict[tuple[int, tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.branch_cap_lens: dict[int, int] = {}
        self.full_rotary_1d: torch.Tensor | None = None
        self.active_rotary_1d: torch.Tensor | None = None
        self.full_attn_mask: torch.Tensor | None = None
        self.bypass_sca = False
        self.skip_prefetch_layers: frozenset[int] = frozenset()
        self.active_layer_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None


def _layer_uses_pool_triton_omnigen2(ctx: _OmniGen2RunCtx, call: int, layer_idx: int) -> bool:
    if ctx.slot_pool is None:
        return False
    if ctx.supply_mode not in ("async_h2d_int8", "async_h2d_bf16", "resident"):
        return False
    if ctx.schedule.retired_refs_for_call(call):
        return False
    specs = ctx.schedule.cached_refs_for_call(call, layer_idx)
    return bool(specs) and all(kind == "cross" for _, kind, _ in specs)


def _omnigen2_joint_block_sca(
    block: Any,
    layer_idx: int,
    active_hs: torch.Tensor,
    temb: torch.Tensor,
    ctx: _OmniGen2RunCtx,
    apply_rotary_fn: Any,
) -> torch.Tensor:
    """Execute one OmniGen2 joint block on compact active tokens and splice cached Pre-RoPE GQA K/V."""
    call = ctx.call
    step = call // ctx.schedule.branches
    branch = call % ctx.schedule.branches
    attn = block.attn
    q_heads = ctx.q_heads
    kv_heads = ctx.kv_heads
    head_dim = ctx.head_dim
    gqa_rep = q_heads // kv_heads

    if block.modulation:
        norm_act, gate_msa, scale_mlp, gate_mlp = block.norm1(active_hs, temb)
    else:
        norm_act = block.norm1(active_hs)
        gate_msa = scale_mlp = gate_mlp = None

    q_act = attn.to_q(norm_act).view(1, -1, q_heads, head_dim)
    k_act = attn.to_k(norm_act).view(1, -1, kv_heads, head_dim)
    v_act = attn.to_v(norm_act).view(1, -1, kv_heads, head_dim)
    if attn.norm_q is not None:
        q_act = attn.norm_q(q_act)
    if attn.norm_k is not None:
        k_act = attn.norm_k(k_act)

    # Capture Pre-RoPE K/V & sketch/drift BEFORE RoPE rotation
    need_cross = ctx.capture_bank is not None and call in ctx.capture_calls
    within_needed = set(ctx.schedule.within_capture_refs_for_call(call))
    if step in ctx.proactive_within_capture_steps:
        within_needed.update(kind_id for kind, kind_id, _, _ in ctx.active_spans if kind == "ref")
    need_sketch = (
        ctx.capture_sketch_bank is not None
        and branch == 0
        and step == ctx.capture_sketch_bank.probe_step
        and layer_idx in ctx.capture_sketch_bank.probe_layers
    )
    need_obs = (
        ctx.online_observer is not None
        and branch == 0
        and step == ctx.online_observer.probe_step
        and layer_idx in ctx.online_observer.probe_layers
    )
    for kind, ref_id, a_s, a_e in ctx.active_spans:
        if kind != "ref":
            continue
        if need_cross or (ref_id in within_needed) or need_sketch or need_obs:
            kk_pre = k_act[:, a_s:a_e]
            vv_raw = v_act[:, a_s:a_e]
            if need_cross and ctx.capture_bank is not None:
                ctx.capture_bank.put_from_device(call, layer_idx, ref_id, kk_pre, vv_raw, copy_stream=ctx.capture_stream)
            if ref_id in within_needed:
                ctx.within_bank.put_from_device(call, layer_idx, ref_id, kk_pre, vv_raw, copy_stream=None)
                ctx.actual_within_anchor_captures_set.add((int(step), int(branch), int(ref_id)))
            if need_sketch and ctx.capture_sketch_bank is not None:
                ctx.capture_sketch_bank.put_from_device(layer_idx, ref_id, kk_pre)
            if need_obs and ctx.online_observer is not None:
                ctx.online_observer.observe_layer(layer_idx, ref_id, kk_pre)

    if ctx.active_rotary_1d is not None:
        q_act = apply_rotary_fn(q_act, ctx.active_rotary_1d, use_real=False)
        k_act = apply_rotary_fn(k_act, ctx.active_rotary_1d, use_real=False)
    q_act = q_act.to(active_hs.dtype)
    k_act = k_act.to(active_hs.dtype)

    cached_specs = ctx.schedule.cached_refs_for_call(call, layer_idx)
    if not cached_specs and not ctx.schedule.retired_refs_for_call(call):
        # Fast path: active spans cover the entire full sequence already in order
        k_full = k_act
        v_full = v_act
        attn_mask_4d = ctx.full_attn_mask[:, :, :, : ctx.total_seq] if ctx.full_attn_mask is not None else None
        q_t = q_act.transpose(1, 2)
        k_t = k_full.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
        v_t = v_full.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask_4d, scale=attn.scale)
    elif _layer_uses_pool_triton_omnigen2(ctx, call, layer_idx):
        assert ctx.slot_pool is not None and ctx.cos_full is not None and ctx.sin_full is not None
        next_l = layer_idx + 1
        n_layers = ctx.cross_bank.n_layers if ctx.cross_bank is not None else 32
        if (
            ctx.ring_buf is not None
            and ctx.cross_bank is not None
            and next_l < n_layers
            and next_l not in ctx.skip_prefetch_layers
            and _layer_uses_pool_triton_omnigen2(ctx, call, next_l)
        ):
            for ref_k, kind, src_call in ctx.schedule.cached_refs_for_call(call, next_l):
                if kind == "cross":
                    pkey = (src_call, next_l, ref_k)
                    if pkey in ctx.cross_bank.entries:
                        ctx.ring_buf.prefetch(pkey, ctx.cross_bank.entries[pkey])

        slot_id = ctx.slot_pool.acquire((call, layer_idx), reader_count=1)
        try:
            k_pool, v_pool = ctx.slot_pool.get_buffers(slot_id)
            k_buf = k_pool[:, : ctx.total_seq]
            v_buf = v_pool[:, : ctx.total_seq]

            # Copy computed active spans (text, fresh refs, noisy) to exact offsets in full seq
            for kind, span_id, a_s, a_e in ctx.active_spans:
                if kind == "text":
                    dst_s, dst_e = 0, ctx.cap_len
                elif kind == "ref":
                    dst_s, dst_e = ctx.ref_spans[span_id]
                else:
                    dst_s, dst_e = ctx.total_seq - ctx.img_len, ctx.total_seq
                k_buf[:, dst_s:dst_e].copy_(k_act[:, a_s:a_e])
                v_buf[:, dst_s:dst_e].copy_(v_act[:, a_s:a_e])

            for ref_k, kind, src_call in cached_specs:
                orig_step = int(src_call) // ctx.schedule.branches
                if kind == "within":
                    ctx.actual_within_origins_read.add(orig_step)
                elif kind == "cross":
                    ctx.actual_cross_origins_read.add(orig_step)
                dst_s, _ = ctx.ref_spans[ref_k]
                pkey = (src_call, layer_idx, ref_k)
                if ctx.supply_mode == "resident":
                    dev_payload = ctx.resident_gpu_bank[pkey]
                else:
                    assert ctx.ring_buf is not None and ctx.cross_bank is not None
                    wt0 = time.perf_counter()
                    _, dev_payload = ctx.ring_buf.wait_ready(pkey, fallback_payload=ctx.cross_bank.entries[pkey])
                    ctx.h2d_sync_wait_s += time.perf_counter() - wt0

                if isinstance(dev_payload, PreRopeInt8KV):
                    triton_int8_dequant_rope_k_and_v_scatter(
                        dev_payload.k_int8,
                        dev_payload.k_scale,
                        dev_payload.v_int8,
                        dev_payload.v_scale,
                        ctx.cos_full,
                        ctx.sin_full,
                        k_buf,
                        v_buf,
                        layout="qwen",
                        group_size=dev_payload.group_size,
                        dst_offset=dst_s,
                        rope_offset=dst_s,
                        use_triton=ctx.use_triton,
                    )
                else:
                    dk, dv = dev_payload
                    triton_bf16_rope_k_and_v_scatter(
                        dk,
                        dv,
                        ctx.cos_full,
                        ctx.sin_full,
                        k_buf,
                        v_buf,
                        layout="qwen",
                        dst_offset=dst_s,
                        rope_offset=dst_s,
                        use_triton=ctx.use_triton,
                    )
                if ctx.ring_buf is not None and ctx.supply_mode != "resident":
                    ctx.ring_buf.release(pkey)

            attn_mask_4d = ctx.full_attn_mask[:, :, :, : ctx.total_seq] if ctx.full_attn_mask is not None else None
            q_t = q_act.transpose(1, 2)
            k_t = k_buf.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
            v_t = v_buf.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask_4d, scale=attn.scale)
        finally:
            ctx.slot_pool.release_reader(slot_id)
    else:
        # Unfused PyTorch fallback (within-round BF16 or sync H2D)
        assert ctx.full_rotary_1d is not None
        retired_set = set(ctx.schedule.retired_refs_for_call(call))
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        # 1. Text
        ts_a, te_a = ctx.active_spans[0][2], ctx.active_spans[0][3]
        k_parts.append(k_act[:, ts_a:te_a])
        v_parts.append(v_act[:, ts_a:te_a])

        # 2. All non-retired refs in index order (matching RoPE layout)
        cached_map = {rk: (kind, src_call) for rk, kind, src_call in cached_specs}
        active_ref_map = {sid: (a_s, a_e) for kind, sid, a_s, a_e in ctx.active_spans if kind == "ref"}
        for rk in range(len(ctx.ref_spans)):
            if rk in retired_set:
                continue
            if rk in active_ref_map:
                a_s, a_e = active_ref_map[rk]
                k_parts.append(k_act[:, a_s:a_e])
                v_parts.append(v_act[:, a_s:a_e])
                continue
            kind, src_call = cached_map[rk]
            orig_step = int(src_call) // ctx.schedule.branches
            if kind == "within":
                ctx.actual_within_origins_read.add(orig_step)
            elif kind == "cross":
                ctx.actual_cross_origins_read.add(orig_step)
            r_s, r_e = ctx.ref_spans[rk]
            if kind == "within":
                k_pre, v_raw = ctx.within_bank.entries[(src_call, layer_idx, rk)]
                k_pre = k_pre.to(device=active_hs.device, dtype=active_hs.dtype)
                v_raw = v_raw.to(device=active_hs.device, dtype=active_hs.dtype)
            else:
                pkey = (src_call, layer_idx, rk)
                if pkey in ctx.resident_gpu_bank:
                    entry = ctx.resident_gpu_bank[pkey]
                    is_host = False
                else:
                    assert ctx.cross_bank is not None
                    entry = ctx.cross_bank.entries[pkey]
                    is_host = True
                if isinstance(entry, PreRopeInt8KV):
                    if is_host and entry.k_int8.device != active_hs.device:
                        tw0 = time.perf_counter()
                        entry = entry.to(active_hs.device, non_blocking=False)
                        if active_hs.device.type == "cuda":
                            torch.cuda.synchronize(active_hs.device)
                        ctx.h2d_sync_wait_s += time.perf_counter() - tw0
                        ctx.h2d_bytes += entry.compressed_bytes
                    k_pre = dequantize_grouped_int8(entry.k_int8, entry.k_scale, out_dtype=active_hs.dtype)
                    v_raw = dequantize_grouped_int8(entry.v_int8, entry.v_scale, out_dtype=active_hs.dtype)
                else:
                    dk, dv = entry
                    if is_host and dk.device != active_hs.device:
                        tw0 = time.perf_counter()
                        k_pre = dk.to(device=active_hs.device, dtype=active_hs.dtype, non_blocking=False)
                        v_raw = dv.to(device=active_hs.device, dtype=active_hs.dtype, non_blocking=False)
                        if active_hs.device.type == "cuda":
                            torch.cuda.synchronize(active_hs.device)
                        ctx.h2d_sync_wait_s += time.perf_counter() - tw0
                        ctx.h2d_bytes += int(dk.numel() * 2 + dv.numel() * 2)
                    else:
                        k_pre = dk.to(device=active_hs.device, dtype=active_hs.dtype)
                        v_raw = dv.to(device=active_hs.device, dtype=active_hs.dtype)
            k_rot = apply_rotary_fn(k_pre, ctx.full_rotary_1d[:, r_s:r_e], use_real=False).to(active_hs.dtype)
            k_parts.append(k_rot)
            v_parts.append(v_raw)

        # 3. Noisy
        ns_a, ne_a = ctx.active_spans[-1][2], ctx.active_spans[-1][3]
        k_parts.append(k_act[:, ns_a:ne_a])
        v_parts.append(v_act[:, ns_a:ne_a])

        k_cat = torch.cat(k_parts, dim=1)
        v_cat = torch.cat(v_parts, dim=1)
        q_t = q_act.transpose(1, 2)
        k_t = k_cat.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
        v_t = v_cat.transpose(1, 2).repeat_interleave(gqa_rep, dim=1)
        kv_len = int(k_cat.shape[1])
        mask_use = (
            torch.ones((1, 1, 1, kv_len), dtype=torch.bool, device=active_hs.device)
            if retired_set and ctx.full_attn_mask is not None
            else (ctx.full_attn_mask[:, :, :, :kv_len] if ctx.full_attn_mask is not None else None)
        )
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask_use, scale=attn.scale)

    attn_out = attn_out.transpose(1, 2).reshape(1, -1, q_heads * head_dim).to(active_hs.dtype)
    attn_out = attn.to_out[1](attn.to_out[0](attn_out))
    if block.modulation:
        active_hs = active_hs + gate_msa.unsqueeze(1).tanh() * block.norm2(attn_out)
        ffn_in = block.ffn_norm1(active_hs) * (1 + scale_mlp.unsqueeze(1))
    else:
        active_hs = active_hs + block.norm2(attn_out)
        ffn_in = block.ffn_norm1(active_hs)

    nctrl = ctx.noisy_ffn_ctrl
    sigma_val = float(ctx.cur_sigma)
    n_text = int(ctx.cap_len)
    n_noisy = int(ctx.img_len)
    has_fresh_refs = any(kind == "ref" for kind, _, _, _ in ctx.active_spans)

    if nctrl is not None and not nctrl.profiling and nctrl.should_skip(step, branch, layer_idx):
        ffn_row_macs = ctx.ffn_row_macs_by_layer.get(layer_idx)
        if ffn_row_macs is None:
            ffn_row_macs = sum(
                int(m.in_features) * int(m.out_features)
                for m in block.feed_forward.modules()
                if isinstance(m, torch.nn.Linear)
            )
            ctx.ffn_row_macs_by_layer[layer_idx] = ffn_row_macs
        if nctrl.cfg.mode == "full_seq":
            pred_tn = nctrl.reconstruct(
                branch,
                layer_idx,
                sigma_val,
                whole_mlp_bypassed=(not has_fresh_refs),
                n_rows=(n_text + n_noisy),
                ffn_row_macs=ffn_row_macs,
                step_idx=step,
            )
            if not has_fresh_refs and int(active_hs.shape[1]) == (n_text + n_noisy):
                ffn_pre_gate = pred_tn
            else:
                pred_txt = pred_tn[:, :n_text]
                pred_noisy = pred_tn[:, n_text:]
                fresh_in = ffn_in[:, n_text : int(ffn_in.shape[1]) - n_noisy]
                if int(fresh_in.shape[1]) > 0:
                    fresh_ffn = block.ffn_norm2(block.feed_forward(fresh_in))
                    ffn_pre_gate = torch.cat([pred_txt, fresh_ffn, pred_noisy], dim=1)
                else:
                    ffn_pre_gate = torch.cat([pred_txt, pred_noisy], dim=1)
        else:
            noisy_ffn = nctrl.reconstruct(
                branch,
                layer_idx,
                sigma_val,
                whole_mlp_bypassed=False,
                n_rows=n_noisy,
                ffn_row_macs=ffn_row_macs,
                step_idx=step,
            )
            prefix_in = ffn_in[:, : int(ffn_in.shape[1]) - n_noisy]
            if int(prefix_in.shape[1]) > 0:
                prefix_ffn = block.ffn_norm2(block.feed_forward(prefix_in))
                ffn_pre_gate = torch.cat([prefix_ffn, noisy_ffn], dim=1)
            else:
                ffn_pre_gate = noisy_ffn
    else:
        ffn_pre_gate = block.ffn_norm2(block.feed_forward(ffn_in))
        if nctrl is not None:
            obs_tensor = (
                torch.cat([ffn_pre_gate[:, :n_text], ffn_pre_gate[:, -n_noisy:]], dim=1)
                if nctrl.cfg.mode == "full_seq"
                else ffn_pre_gate[:, -n_noisy:]
            )
            if nctrl.profiling:
                nctrl.profile_observe(step, branch, layer_idx, sigma_val, obs_tensor)
            elif nctrl.should_observe(step, branch, layer_idx):
                nctrl.record_anchor(branch, layer_idx, sigma_val, obs_tensor)

    if block.modulation:
        active_hs = active_hs + gate_mlp.unsqueeze(1).tanh() * ffn_pre_gate
    else:
        active_hs = active_hs + ffn_pre_gate
    return active_hs


# ---------------------------------------------------------------------------
# Runtime Class: Capture, Cross-Round Reuse, C1+C2, 50-Step 3-Branch CFG
# ---------------------------------------------------------------------------


class PerRefOmniGen2SCARuntime:
    """Zero-offload standalone runtime for OmniGen2 matching PerRefQwenSCARuntime semantics."""

    def __init__(
        self,
        bundle: OmniGen2Bundle,
        *,
        height: int = 512,
        width: int = 512,
        text_guidance_scale: float = 5.0,
        image_guidance_scale: float = 2.0,
        cfg_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self.pipe = bundle
        self.model = bundle.transformer
        self.height = int(height)
        self.width = int(width)
        self.text_guidance_scale = float(text_guidance_scale)
        self.image_guidance_scale = float(image_guidance_scale)
        self.cfg_range = (float(cfg_range[0]), float(cfg_range[1]))
        self.n_layers = len(bundle.transformer.layers)
        self.q_heads = int(bundle.transformer.config.num_attention_heads)
        self.kv_heads = int(bundle.transformer.config.num_kv_heads)
        self.head_dim = int(bundle.transformer.config.hidden_size) // self.q_heads
        self._active_ctx: _OmniGen2RunCtx | None = None
        self._dbcache_ctrl: dict[str, Any] | None = None
        self._teacache_ctrl: dict[str, Any] | None = None

    @staticmethod
    def _ensure_div16_rgb(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
        rgb = img.convert("RGB")
        if rgb.size != (target_w, target_h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return rgb

    def _encode_ref_latents(
        self,
        images: list[Image.Image],
        image_hashes: list[str],
        *,
        frontend_cache: OmniGen2ZeroDriftFrontendCache | None,
        use_c1_cache: bool,
        populate_frontend_cache: bool,
    ) -> tuple[list[torch.Tensor], float]:
        t0 = time.perf_counter()
        dev = self.pipe.device
        vae = self.pipe.vae
        shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        scale = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
        out: list[torch.Tensor] = []
        with torch.no_grad():
            for im, sha in zip(images, image_hashes):
                key = (str(sha), int(im.size[1]), int(im.size[0]))
                if use_c1_cache and frontend_cache is not None and key in frontend_cache.c1_vae:
                    frontend_cache.c1_hits += 1
                    out.append(frontend_cache.c1_vae[key].to(dev))
                    continue
                if use_c1_cache and frontend_cache is not None:
                    frontend_cache.c1_misses += 1
                arr = torch.from_numpy(np.array(im)).float().permute(2, 0, 1).unsqueeze(0)
                arr = (arr / 127.5 - 1.0).to(device=dev, dtype=vae.dtype)
                z = vae.encode(arr).latent_dist.mode()
                z = ((z - shift) * scale).squeeze(0).to(torch.bfloat16).contiguous()
                out.append(z)
                if (use_c1_cache or populate_frontend_cache) and frontend_cache is not None:
                    frontend_cache.c1_vae[key] = z.detach()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return out, time.perf_counter() - t0

    def _encode_mllm_conditioning(
        self,
        prompt: str,
        ref_images: list[Image.Image] | None,
        ref_hashes: list[str] | None,
        *,
        frontend_cache: OmniGen2ZeroDriftFrontendCache | None,
        use_c2_vit_cache: bool,
        populate_frontend_cache: bool,
        target_height: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        t0 = time.perf_counter()
        dev = self.pipe.device
        proc = self.pipe.processor
        mllm = self.pipe.mllm
        max_axis0 = int(self.model.config.axes_lens[0])
        patch_sz = int(self.model.config.patch_size)
        eff_h = int(target_height) if target_height is not None else int(self.height)
        noisy_h_tok = eff_h // (8 * patch_sz)
        n_refs = len(ref_images) if ref_images else 0
        ref_h_tok_sum = (
            sum(max(1, int(im.size[1]) // (8 * patch_sz)) for im in ref_images) if ref_images else 0
        )
        # Leave generous headroom for RoPE axis-0 across actual target + per-ref height tokens
        budget_tok = max(128, max_axis0 - (ref_h_tok_sum + max(noisy_h_tok, 64)) - 24)
        thumb_side = 224 if (n_refs * 66 + 96 <= budget_tok) else 168

        max_allowed_cap = max(16, max_axis0 - (ref_h_tok_sum + noisy_h_tok) - 2)
        if ref_images and len(ref_images) > 0:
            for cand_side in (thumb_side, 112, 56):
                thumbs = [im.resize((cand_side, cand_side), Image.Resampling.LANCZOS) for im in ref_images]
                content: Any = [{"type": "image", "image": t} for t in thumbs] + [{"type": "text", "text": str(prompt)}]
                msgs = [{"role": "system", "content": OMNIGEN2_SYSTEM_PROMPT}, {"role": "user", "content": content}]
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                inp = proc(text=[txt], images=thumbs, padding=True, return_tensors="pt").to(dev)
                if int(inp.input_ids.shape[1]) <= max_allowed_cap:
                    break
        else:
            txt = (
                f"<|im_start|>system\n{OMNIGEN2_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
            )
            inp = proc.tokenizer(
                txt, padding="longest", max_length=min(512, max_allowed_cap), truncation=True, return_tensors="pt"
            ).to(dev)

        # Optional C2 ViT thumbnail cache via QwenZeroDriftFrontendCache hook (handles transformers 5.x cleanly)
        vis_mod = getattr(mllm, "visual", None)
        if vis_mod is None and hasattr(mllm, "model"):
            vis_mod = getattr(mllm.model, "visual", None)
        use_hook = (
            vis_mod is not None
            and bool(ref_images)
            and bool(ref_hashes)
            and frontend_cache is not None
            and (use_c2_vit_cache or populate_frontend_cache)
            and ("pixel_values" in inp)
        )
        vit_ctx = (
            install_vit_cache_hook(
                vis_mod,
                frontend_cache._vit_delegate if use_c2_vit_cache else None,
                active_image_hashes=list(ref_hashes or []),
                populate=bool(populate_frontend_cache),
                require_batch_exact=True,
            )
            if use_hook
            else contextlib.nullcontext()
        )
        with vit_ctx, torch.no_grad():
            out = mllm(**inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[-1].to(torch.bfloat16)
            mask = inp.attention_mask.bool()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return hs, mask, time.perf_counter() - t0

    @contextlib.contextmanager
    def _installed(self, ctx: _OmniGen2RunCtx):
        tr = self.model
        orig_fwd = tr.forward
        orig_block_fwds = [blk.forward for blk in tr.layers]
        tr_mod = self.pipe.transformer_mod
        apply_rotary_fn = tr_mod.apply_rotary_emb
        self._active_ctx = ctx

        def _run_layers_dbcache(
            hidden_states_in: torch.Tensor,
            layer_fn: Callable[[int, torch.Tensor], torch.Tensor],
            *,
            branch_key: str,
            ntail: int,
            active_sig: Any,
            force_compute: bool = False,
            prefetch_layer_fn: Callable[[int], None] | None = None,
            on_skip_fn: Callable[[], None] | None = None,
        ) -> torch.Tensor:
            n_layers = len(tr.layers)
            db_ctrl = self._dbcache_ctrl
            if db_ctrl is None:
                cur_x = hidden_states_in
                for l_i in range(n_layers):
                    cur_x = layer_fn(l_i, cur_x)
                return cur_x

            eff_cfg: DBCacheConfig = db_ctrl["cfg"]
            dc_stats: DBCacheStats = db_ctrl["stats"]
            dc_state = dc_stats.branches.setdefault(branch_key, DBCacheBranchState())
            if active_sig is not None:
                if dc_state.last_active_sig is not None and active_sig != dc_state.last_active_sig:
                    dc_state.prev_fn_residual = None
                    dc_state.cached_mn_hs_res = None
                    dc_state.continuous_cached = 0
                dc_state.last_active_sig = active_sig

            fn = max(1, min(int(eff_cfg.fn_blocks), max(1, n_layers - 1)))
            bn = max(0, min(int(eff_cfg.bn_blocks), max(0, n_layers - fn)))
            mid_end = n_layers - bn
            cur_x = hidden_states_in
            orig_x = cur_x
            for l_i in range(fn):
                cur_x = layer_fn(l_i, cur_x)
            fn_res = cur_x - orig_x
            fn_res_cmp = fn_res[:, -int(ntail) :] if (ntail > 0 and ntail <= fn_res.shape[1]) else fn_res

            has_cache = (
                dc_state.cached_mn_hs_res is not None
                and tuple(dc_state.cached_mn_hs_res.shape) == tuple(cur_x.shape)
            )
            if force_compute:
                dc_state.total_calls += 1
                dc_state.continuous_cached = 0
                should_compute = True
            else:
                should_compute = _should_compute_dbcache(
                    dc_state,
                    fn_res_cmp,
                    cfg=eff_cfg,
                    total_steps=int(db_ctrl.get("num_steps", OMNIGEN2_NUM_STEPS)),
                )

            if not should_compute and has_cache:
                assert dc_state.cached_mn_hs_res is not None
                if on_skip_fn is not None:
                    on_skip_fn()
                cur_x = cur_x + dc_state.cached_mn_hs_res
            else:
                if prefetch_layer_fn is not None:
                    prefetch_layer_fn(fn)
                mid_in = cur_x
                for l_i in range(fn, mid_end):
                    cur_x = layer_fn(l_i, cur_x)
                dc_state.cached_mn_hs_res = (cur_x - mid_in).detach()
                dc_state.prev_fn_residual = fn_res_cmp.detach()

            if prefetch_layer_fn is not None and mid_end < n_layers:
                prefetch_layer_fn(mid_end)
            for l_i in range(mid_end, n_layers):
                cur_x = layer_fn(l_i, cur_x)
            dc_state.cnt += 1
            return cur_x

        def _run_layers_teacache(
            hidden_states_in: torch.Tensor,
            layer_fn: Callable[[int, torch.Tensor], torch.Tensor],
            *,
            temb: torch.Tensor,
            branch_key: str,
            ntail: int,
            active_sig: Any,
            force_compute: bool = False,
            on_skip_fn: Callable[[], None] | None = None,
        ) -> torch.Tensor:
            n_layers = len(tr.layers)
            tc_ctrl = self._teacache_ctrl
            if tc_ctrl is None:
                cur_x = hidden_states_in
                for l_i in range(n_layers):
                    cur_x = layer_fn(l_i, cur_x)
                return cur_x

            tc_stats: TeaCacheStats = tc_ctrl["stats"]
            tc_state = tc_stats.branches.setdefault(branch_key, TeaCacheBranchState())
            last_sigs = tc_ctrl.setdefault("last_sigs", {})
            if active_sig is not None:
                prev_sig = last_sigs.get(branch_key)
                if prev_sig is not None and active_sig != prev_sig:
                    tc_state.prev_modulated_input = None
                    tc_state.prev_residual = None
                    tc_state.accumulated_rel_l1 = 0.0
                last_sigs[branch_key] = active_sig

            blk0 = tr.layers[0]
            mod_inp = blk0.norm1(hidden_states_in, temb)[0] if blk0.modulation else blk0.norm1(hidden_states_in)
            mod_cmp = mod_inp[:, -int(ntail) :] if (0 < int(ntail) < int(mod_inp.shape[1])) else mod_inp
            if force_compute:
                tc_state.prev_residual = None
                tc_state.accumulated_rel_l1 = 0.0
            should_compute = _should_compute_teacache(
                tc_state,
                mod_cmp,
                rescale_fn=tc_ctrl["rescale_fn"],
                rel_l1_thresh=float(tc_ctrl["rel_l1_thresh"]),
                total_steps=int(tc_ctrl.get("num_steps", OMNIGEN2_NUM_STEPS)),
            )
            if (
                not should_compute
                and tc_state.prev_residual is not None
                and tuple(tc_state.prev_residual.shape) == tuple(hidden_states_in.shape)
            ):
                if on_skip_fn is not None:
                    on_skip_fn()
                cur_x = hidden_states_in + tc_state.prev_residual
            else:
                cur_x = hidden_states_in
                for l_i in range(n_layers):
                    cur_x = layer_fn(l_i, cur_x)
                tc_state.prev_residual = (cur_x - hidden_states_in).detach()

            tc_state.prev_modulated_input = mod_cmp.detach()
            tc_state.cnt += 1
            return cur_x

        def _sca_tr_forward(
            hidden_states: torch.Tensor | list[torch.Tensor],
            timestep: torch.Tensor,
            text_hidden_states: torch.Tensor,
            freqs_cis: list[torch.Tensor],
            text_attention_mask: torch.Tensor,
            ref_image_hidden_states: list[list[torch.Tensor]] | None = None,
            attention_kwargs: dict[str, Any] | None = None,
            return_dict: bool = False,
        ):
            # Branches without reference images (e.g., full_uncond in 3-branch CFG)
            if ref_image_hidden_states is None:
                if self._dbcache_ctrl is None and self._teacache_ctrl is None:
                    ctx.bypass_sca = True
                    try:
                        return orig_fwd(
                            hidden_states=hidden_states,
                            timestep=timestep,
                            text_hidden_states=text_hidden_states,
                            freqs_cis=freqs_cis,
                            text_attention_mask=text_attention_mask,
                            ref_image_hidden_states=None,
                            attention_kwargs=attention_kwargs,
                            return_dict=return_dict,
                        )
                    finally:
                        ctx.bypass_sca = False
                is_tensor_u = isinstance(hidden_states, torch.Tensor)
                hs_u = [h for h in hidden_states] if is_tensor_u else list(hidden_states)
                dev_u = hs_u[0].device
                temb_u, txt_u = tr.time_caption_embed(timestep, text_hidden_states, hs_u[0].dtype)
                (
                    pad_hs_u,
                    pad_ref_u,
                    img_mask_u,
                    ref_mask_u,
                    l_ref_u,
                    l_img_u,
                    ref_sz_u,
                    img_sz_u,
                ) = tr.flat_and_pad_to_seq(hs_u, None)
                ctx_rot_u, ref_rot_u, noi_rot_u, full_rot_u, enc_sl_u, seq_sl_u = tr.rope_embedder(
                    freqs_cis, text_attention_mask, l_ref_u, l_img_u, ref_sz_u, img_sz_u, dev_u
                )
                for cl_u in tr.context_refiner:
                    txt_u = cl_u(txt_u, text_attention_mask, ctx_rot_u)
                comb_u = tr.img_patch_embed_and_refine(
                    pad_hs_u, pad_ref_u, img_mask_u, ref_mask_u, noi_rot_u, ref_rot_u, l_ref_u, l_img_u, temb_u
                )
                max_sl_u = max(seq_sl_u)
                mask_u = pad_hs_u.new_zeros(len(hs_u), max_sl_u, dtype=torch.bool)
                joint_u = pad_hs_u.new_zeros(len(hs_u), max_sl_u, tr.config.hidden_size)
                for i_u, (esl_u, sl_u) in enumerate(zip(enc_sl_u, seq_sl_u)):
                    mask_u[i_u, :sl_u] = True
                    joint_u[i_u, :esl_u] = txt_u[i_u, :esl_u]
                    joint_u[i_u, esl_u:sl_u] = comb_u[i_u, : sl_u - esl_u]
                if self._dbcache_ctrl is not None:
                    b2_state = self._dbcache_ctrl["stats"].branches.get("b2")
                    b2_step = b2_state.cnt if b2_state is not None else 0
                    fn_b_u = max(1, min(int(self._dbcache_ctrl["cfg"].fn_blocks), max(1, len(tr.layers) - 1)))
                    bn_b_u = max(0, min(int(self._dbcache_ctrl["cfg"].bn_blocks), max(0, len(tr.layers) - fn_b_u)))
                    mn_b_u = max(0, len(tr.layers) - fn_b_u - bn_b_u)
                    b2_layer_mac = int(
                        per_ref_omnigen2_call_macs(
                            tr,
                            n_text=int(enc_sl_u[0]),
                            n_noisy=int(l_img_u[0]),
                            ref_tokens=[],
                            fresh_refs=[],
                            retired_refs=(),
                            has_refs=False,
                        )["per_joint_layer"]
                    )

                    def _on_skip_b2() -> None:
                        self._dbcache_ctrl["omitted_n2_macs"] = int(
                            self._dbcache_ctrl.get("omitted_n2_macs", 0)
                        ) + int(mn_b_u * b2_layer_mac)

                    joint_u = _run_layers_dbcache(
                        joint_u,
                        lambda li, hx: tr.layers[li](hx, mask_u, full_rot_u, temb_u),
                        branch_key="b2",
                        ntail=int(l_img_u[0]),
                        active_sig="no_ref",
                        force_compute=(b2_step in self._dbcache_ctrl.get("force_steps", frozenset())),
                        on_skip_fn=_on_skip_b2,
                    )
                else:
                    assert self._teacache_ctrl is not None
                    tc_stats_u: TeaCacheStats = self._teacache_ctrl["stats"]
                    tc_state_u = tc_stats_u.branches.setdefault("b2", TeaCacheBranchState())
                    b2_step = tc_state_u.cnt
                    blk0_u = tr.layers[0]
                    mod_inp_u = blk0_u.norm1(joint_u, temb_u)[0] if blk0_u.modulation else blk0_u.norm1(joint_u)
                    n_tail_u = int(l_img_u[0])
                    mod_cmp_u = mod_inp_u[:, -n_tail_u:] if 0 < n_tail_u < int(mod_inp_u.shape[1]) else mod_inp_u
                    if b2_step in self._teacache_ctrl.get("force_steps", frozenset()):
                        tc_state_u.prev_residual = None
                        tc_state_u.accumulated_rel_l1 = 0.0
                    should_u = _should_compute_teacache(
                        tc_state_u,
                        mod_cmp_u,
                        rescale_fn=self._teacache_ctrl["rescale_fn"],
                        rel_l1_thresh=float(self._teacache_ctrl["rel_l1_thresh"]),
                        total_steps=int(self._teacache_ctrl.get("num_steps", OMNIGEN2_NUM_STEPS)),
                    )
                    if (
                        not should_u
                        and tc_state_u.prev_residual is not None
                        and tuple(tc_state_u.prev_residual.shape) == tuple(joint_u.shape)
                    ):
                        b2_layer_mac = int(
                            per_ref_omnigen2_call_macs(
                                tr,
                                n_text=int(enc_sl_u[0]),
                                n_noisy=int(l_img_u[0]),
                                ref_tokens=[],
                                fresh_refs=[],
                                retired_refs=(),
                                has_refs=False,
                            )["per_joint_layer"]
                        )
                        self._teacache_ctrl["omitted_n2_macs"] = int(
                            self._teacache_ctrl.get("omitted_n2_macs", 0)
                        ) + int(len(tr.layers) * b2_layer_mac)
                        joint_u = joint_u + tc_state_u.prev_residual
                    else:
                        ori_u = joint_u
                        for li in range(len(tr.layers)):
                            joint_u = tr.layers[li](joint_u, mask_u, full_rot_u, temb_u)
                        tc_state_u.prev_residual = (joint_u - ori_u).detach()
                    tc_state_u.prev_modulated_input = mod_cmp_u.detach()
                    tc_state_u.cnt += 1
                joint_u = tr.norm_out(joint_u, temb_u)
                p_u = int(tr.config.patch_size)
                outs_u = [
                    tr_mod.rearrange(
                        joint_u[i_u][sl_u - im_lu : sl_u],
                        "(h w) (p1 p2 c) -> c (h p1) (w p2)",
                        h=hs_i // p_u,
                        w=ws_i // p_u,
                        p1=p_u,
                        p2=p_u,
                    )
                    for i_u, ((hs_i, ws_i), im_lu, sl_u) in enumerate(zip(img_sz_u, l_img_u, seq_sl_u))
                ]
                out_res_u = torch.stack(outs_u, dim=0) if is_tensor_u else outs_u
                return out_res_u if not return_dict else tr_mod.Transformer2DModelOutput(sample=out_res_u)

            ctx.call += 1
            call = ctx.call
            ctx.cur_sigma = float(timestep.flatten()[0].item())
            step_idx = call // max(1, ctx.schedule.branches)
            br_idx = call % max(1, ctx.schedule.branches)
            is_tensor_in = isinstance(hidden_states, torch.Tensor)
            hs_list = [h for h in hidden_states] if is_tensor_in else list(hidden_states)
            device = hs_list[0].device

            # Exact fast passthrough when no SCA, capture, sketch, observer, N1, or temporal cache applies.
            if self._dbcache_ctrl is None and self._teacache_ctrl is None:
                has_cached_or_retired = bool(ctx.schedule.retired_refs_for_call(call)) or any(
                    ctx.schedule.cached_refs_for_call(call, l_i) for l_i in range(len(tr.layers))
                )
                want_cross_cap = ctx.capture_bank is not None and call in ctx.capture_calls
                want_within_cap = bool(ctx.schedule.within_capture_refs_for_call(call)) or (
                    step_idx in ctx.proactive_within_capture_steps
                )
                want_sketch_cap = (
                    ctx.capture_sketch_bank is not None
                    and br_idx == 0
                    and step_idx == ctx.capture_sketch_bank.probe_step
                )
                want_obs_probe = (
                    ctx.online_observer is not None
                    and br_idx == 0
                    and step_idx == ctx.online_observer.probe_step
                )
                want_noisy_ffn = ctx.noisy_ffn_ctrl is not None and (
                    ctx.noisy_ffn_ctrl.profiling
                    or any(
                        ctx.noisy_ffn_ctrl.should_observe(step_idx, br_idx, l_i)
                        or ctx.noisy_ffn_ctrl.should_skip(step_idx, br_idx, l_i)
                        for l_i in range(len(tr.layers))
                    )
                )
                if not (
                    has_cached_or_retired
                    or want_cross_cap
                    or want_within_cap
                    or want_sketch_cap
                    or want_obs_probe
                    or want_noisy_ffn
                ):
                    if br_idx not in ctx.branch_cap_lens:
                        ctx.branch_cap_lens[br_idx] = int(text_attention_mask[0].sum().item())
                    cap_len_p = ctx.branch_cap_lens[br_idx]
                    p_p = int(tr.config.patch_size)
                    img_len_p = (int(hs_list[0].shape[-2]) // p_p) * (int(hs_list[0].shape[-1]) // p_p)
                    ref_list_p = ref_image_hidden_states[0] if (ref_image_hidden_states and ref_image_hidden_states[0] is not None) else []
                    ref_lens_p = [(int(r.shape[-2]) // p_p) * (int(r.shape[-1]) // p_p) for r in ref_list_p]
                    if not ctx.ref_tokens:
                        ctx.ref_tokens = list(ref_lens_p)
                        ctx.n_noisy = img_len_p
                        ctx.n_text = cap_len_p
                    nat_sig_p = (True, cap_len_p, img_len_p, tuple(range(len(ref_lens_p))), ())
                    if nat_sig_p not in ctx.mac_cache:
                        ctx.mac_cache[nat_sig_p] = per_ref_omnigen2_call_macs(
                            tr, n_text=cap_len_p, n_noisy=img_len_p, ref_tokens=ref_lens_p, fresh_refs=list(range(len(ref_lens_p))), has_refs=True
                        )
                    mac_p = int(ctx.mac_cache[nat_sig_p]["total"])
                    ctx.theoretical_native += mac_p
                    ctx.theoretical_method += mac_p
                    ctx.bypass_sca = True
                    try:
                        return orig_fwd(
                            hidden_states=hidden_states,
                            timestep=timestep,
                            text_hidden_states=text_hidden_states,
                            freqs_cis=freqs_cis,
                            text_attention_mask=text_attention_mask,
                            ref_image_hidden_states=ref_image_hidden_states,
                            attention_kwargs=attention_kwargs,
                            return_dict=return_dict,
                        )
                    finally:
                        ctx.bypass_sca = False

            temb, txt_emb = tr.time_caption_embed(timestep, text_hidden_states, hs_list[0].dtype)
            (
                pad_hs,
                pad_ref_hs,
                img_mask,
                ref_img_mask,
                l_eff_ref_len,
                l_eff_img_len,
                ref_img_sizes,
                img_sizes,
            ) = tr.flat_and_pad_to_seq(hs_list, ref_image_hidden_states)
            (
                ctx_rot,
                ref_rot,
                noi_rot,
                full_rot,
                enc_seq_lens,
                seq_lens,
            ) = tr.rope_embedder(
                freqs_cis, text_attention_mask, l_eff_ref_len, l_eff_img_len, ref_img_sizes, img_sizes, device
            )
            for clayer in tr.context_refiner:
                txt_emb = clayer(txt_emb, text_attention_mask, ctx_rot)

            cap_len = int(enc_seq_lens[0])
            seq_len = int(seq_lens[0])
            img_len = int(l_eff_img_len[0])
            ref_lens = [int(x) for x in l_eff_ref_len[0]]
            ctx.cap_len = cap_len
            ctx.img_len = img_len
            ctx.total_seq = seq_len
            if not ctx.ref_tokens:
                ctx.ref_tokens = list(ref_lens)
                ctx.n_noisy = img_len
                ctx.n_text = cap_len

            spans: list[tuple[int, int]] = []
            cur = cap_len
            for rl in ref_lens:
                spans.append((cur, cur + rl))
                cur += rl
            ctx.ref_spans = spans
            ctx.full_rotary_1d = full_rot[:, :seq_len]
            rot_key = (cap_len, tuple(ref_lens), img_len)
            cached_rot = ctx.rot_cache.get(rot_key)
            if cached_rot is None:
                cached_rot = freqs_cis_to_cos_sin(ctx.full_rotary_1d[0])
                ctx.rot_cache[rot_key] = cached_rot
            ctx.cos_full, ctx.sin_full = cached_rot

            # Check if EVERY joint layer reuses the same refs -> skip ref_image_refiner for reused refs!
            retired = set(ctx.schedule.retired_refs_for_call(call))
            always_reused_all_layers = set(range(len(ref_lens)))
            for l_i in range(len(tr.layers)):
                re_l = set(ctx.schedule.cached_refs_for_call(call, l_i))
                # cached_refs_for_call returns tuples (ref_k, kind, src_call)
                re_ids = {rk for rk, _, _ in re_l}
                always_reused_all_layers &= re_ids
            fresh_refiner_ids = [k for k in range(len(ref_lens)) if k not in always_reused_all_layers and k not in retired]
            all_refs_fresh = (not retired) and (len(fresh_refiner_ids) == len(ref_lens))

            if all_refs_fresh:
                # Exact parity with OmniGen2Transformer2DModel.forward when all refs are fresh (probe/capture steps).
                comb_img = tr.img_patch_embed_and_refine(
                    pad_hs, pad_ref_hs, img_mask, ref_img_mask, noi_rot, ref_rot, l_eff_ref_len, l_eff_img_len, temb
                )
                active_hs = pad_hs.new_zeros((1, seq_len, tr.config.hidden_size))
                active_hs[0, :cap_len] = txt_emb[0, :cap_len]
                active_hs[0, cap_len:seq_len] = comb_img[0, : seq_len - cap_len]
                act_spans = (
                    [("text", -1, 0, cap_len)]
                    + [("ref", j, spans[j][0], spans[j][1]) for j in range(len(ref_lens))]
                    + [("noisy", -1, seq_len - img_len, seq_len)]
                )
                ctx.active_spans = act_spans
                ctx.active_rotary_1d = full_rot[:, :seq_len]
            else:
                # Embed noisy + noise_refiner + ONLY needed refs in ref_image_refiner
                hs_emb = tr.x_embedder(pad_hs)
                for nlayer in tr.noise_refiner:
                    hs_emb = nlayer(hs_emb, img_mask, noi_rot, temb)

                active_ref_embs: dict[int, torch.Tensor] = {}
                if fresh_refiner_ids:
                    ref_emb_all = tr.ref_image_patch_embedder(pad_ref_hs)
                    shift = 0
                    raw_slices: list[tuple[int, int, int]] = []
                    for j, rl in enumerate(ref_lens):
                        if j in fresh_refiner_ids:
                            raw_slices.append((j, shift, rl))
                        shift += rl
                    max_rl = max(rl for _, _, rl in raw_slices)
                    n_fr = len(raw_slices)
                    b_mask = ref_emb_all.new_zeros((n_fr, max_rl), dtype=torch.bool)
                    b_hs = ref_emb_all.new_zeros((n_fr, max_rl, tr.config.hidden_size))
                    b_rot = hs_emb.new_zeros((n_fr, max_rl, ref_rot.shape[-1]), dtype=ref_rot.dtype)
                    b_temb = temb.expand(n_fr, *temb.shape[1:]).contiguous()
                    for r_pos, (j, sh, rl) in enumerate(raw_slices):
                        b_mask[r_pos, :rl] = True
                        b_hs[r_pos, :rl] = ref_emb_all[0, sh : sh + rl] + tr.image_index_embedding[j]
                        b_rot[r_pos, :rl] = ref_rot[0, sh : sh + rl]
                    for rlayer in tr.ref_image_refiner:
                        b_hs = rlayer(b_hs, b_mask, b_rot, b_temb)
                    for r_pos, (j, _, rl) in enumerate(raw_slices):
                        active_ref_embs[j] = b_hs[r_pos : r_pos + 1, :rl]

                # Build compact initial active_hs = [text, fresh_refs..., noisy] and matching RoPE
                act_parts = [txt_emb[:, :cap_len]]
                rot_parts = [full_rot[:, :cap_len]]
                act_spans = [("text", -1, 0, cap_len)]
                a_cur = cap_len
                for j in sorted(fresh_refiner_ids):
                    r_ten = active_ref_embs[j]
                    rl = int(r_ten.shape[1])
                    rs, re = spans[j]
                    act_parts.append(r_ten)
                    rot_parts.append(full_rot[:, rs:re])
                    act_spans.append(("ref", j, a_cur, a_cur + rl))
                    a_cur += rl
                noisy_s = seq_len - img_len
                act_parts.append(hs_emb[:, :img_len])
                rot_parts.append(full_rot[:, noisy_s:seq_len])
                act_spans.append(("noisy", -1, a_cur, a_cur + img_len))
                a_cur += img_len

                active_hs = torch.cat(act_parts, dim=1)
                ctx.active_spans = act_spans
                ctx.active_rotary_1d = torch.cat(rot_parts, dim=1)
            ctx.full_attn_mask = torch.ones((1, 1, 1, seq_len), dtype=torch.bool, device=device)

            # Update analytic MAC accounting once per unique signature
            sig = (True, cap_len, img_len, tuple(sorted(fresh_refiner_ids)), tuple(sorted(retired)))
            if sig not in ctx.mac_cache:
                ctx.mac_cache[sig] = per_ref_omnigen2_call_macs(
                    tr, n_text=cap_len, n_noisy=img_len, ref_tokens=ref_lens, fresh_refs=fresh_refiner_ids, retired_refs=retired, has_refs=True
                )
            nat_sig = (True, cap_len, img_len, tuple(range(len(ref_lens))), ())
            if nat_sig not in ctx.mac_cache:
                ctx.mac_cache[nat_sig] = per_ref_omnigen2_call_macs(
                    tr, n_text=cap_len, n_noisy=img_len, ref_tokens=ref_lens, fresh_refs=list(range(len(ref_lens))), has_refs=True
                )
            ctx.theoretical_native += int(ctx.mac_cache[nat_sig]["total"])
            ctx.theoretical_method += int(ctx.mac_cache[sig]["total"])

            def _prefetch_layer(target_l: int) -> None:
                if (
                    ctx.ring_buf is not None
                    and ctx.cross_bank is not None
                    and 0 <= target_l < len(tr.layers)
                    and _layer_uses_pool_triton_omnigen2(ctx, call, target_l)
                ):
                    for ref_k, kind, src_call in ctx.schedule.cached_refs_for_call(call, target_l):
                        if kind == "cross":
                            pkey = (src_call, target_l, ref_k)
                            if pkey in ctx.cross_bank.entries:
                                ctx.ring_buf.prefetch(pkey, ctx.cross_bank.entries[pkey])

            def _drain_ring() -> None:
                if ctx.ring_buf is not None:
                    ctx.ring_buf.release_all()

            if self._dbcache_ctrl is not None:
                fn_b = max(1, min(int(self._dbcache_ctrl["cfg"].fn_blocks), max(1, len(tr.layers) - 1)))
                bn_b = max(0, min(int(self._dbcache_ctrl["cfg"].bn_blocks), max(0, len(tr.layers) - fn_b)))
                ctx.skip_prefetch_layers = frozenset({fn_b, len(tr.layers) - bn_b})
            else:
                ctx.skip_prefetch_layers = frozenset()

            _prefetch_layer(0)
            try:
                step_idx = call // max(1, ctx.schedule.branches)
                br_idx = call % max(1, ctx.schedule.branches)
                any_cap = (
                    (ctx.capture_bank is not None and call in ctx.capture_calls)
                    or (ctx.online_observer is not None and step_idx == ctx.online_observer.probe_step)
                    or bool(ctx.schedule.within_capture_refs_for_call(call))
                    or (step_idx in ctx.proactive_within_capture_steps)
                )
                active_sig_cur = (
                    tuple(sorted(fresh_refiner_ids)),
                    tuple(sorted(retired)),
                    tuple((rk, kind) for rk, kind, _ in ctx.schedule.cached_refs_for_call(call, 0)),
                )
                per_layer_ref_mac = int(ctx.mac_cache[sig]["per_joint_layer"])
                if self._teacache_ctrl is not None:
                    force_tc = any_cap or (step_idx in self._teacache_ctrl.get("force_steps", frozenset()))

                    def _on_skip_tc_ref() -> None:
                        _drain_ring()
                        self._teacache_ctrl["omitted_n2_macs"] = int(
                            self._teacache_ctrl.get("omitted_n2_macs", 0)
                        ) + int(len(tr.layers) * per_layer_ref_mac)

                    cur_hs = _run_layers_teacache(
                        active_hs,
                        lambda l_idx, hx: _omnigen2_joint_block_sca(tr.layers[l_idx], l_idx, hx, temb, ctx, apply_rotary_fn),
                        temb=temb,
                        branch_key=f"b{br_idx}",
                        ntail=img_len,
                        active_sig=active_sig_cur,
                        force_compute=force_tc,
                        on_skip_fn=_on_skip_tc_ref,
                    )
                else:
                    force_db = any_cap or (
                        self._dbcache_ctrl is not None and step_idx in self._dbcache_ctrl.get("force_steps", frozenset())
                    )

                    def _on_skip_db_ref() -> None:
                        _drain_ring()
                        if self._dbcache_ctrl is not None:
                            fn_b_r = max(1, min(int(self._dbcache_ctrl["cfg"].fn_blocks), max(1, len(tr.layers) - 1)))
                            bn_b_r = max(0, min(int(self._dbcache_ctrl["cfg"].bn_blocks), max(0, len(tr.layers) - fn_b_r)))
                            mn_b_r = max(0, len(tr.layers) - fn_b_r - bn_b_r)
                            self._dbcache_ctrl["omitted_n2_macs"] = int(
                                self._dbcache_ctrl.get("omitted_n2_macs", 0)
                            ) + int(mn_b_r * per_layer_ref_mac)

                    cur_hs = _run_layers_dbcache(
                        active_hs,
                        lambda l_idx, hx: _omnigen2_joint_block_sca(tr.layers[l_idx], l_idx, hx, temb, ctx, apply_rotary_fn),
                        branch_key=f"b{br_idx}",
                        ntail=img_len,
                        active_sig=active_sig_cur,
                        force_compute=force_db,
                        prefetch_layer_fn=_prefetch_layer,
                        on_skip_fn=_on_skip_db_ref,
                    )
            finally:
                ctx.skip_prefetch_layers = frozenset()
                _drain_ring()

            noisy_out = tr.norm_out(cur_hs, temb)[:, -img_len:] if all_refs_fresh else tr.norm_out(cur_hs[:, -img_len:], temb)
            p = int(tr.config.patch_size)
            h_p, w_p = img_sizes[0][0] // p, img_sizes[0][1] // p
            out_img = tr_mod.rearrange(noisy_out[0], "(h w) (p1 p2 c) -> c (h p1) (w p2)", h=h_p, w=w_p, p1=p, p2=p)
            if is_tensor_in:
                out_tensor = out_img.unsqueeze(0)
            else:
                out_tensor = [out_img]
            return out_tensor if not return_dict else tr_mod.Transformer2DModelOutput(sample=out_tensor)

        tr.forward = _sca_tr_forward  # type: ignore[method-assign]
        try:
            yield ctx
        finally:
            self._active_ctx = None
            tr.forward = orig_fwd  # type: ignore[method-assign]
            for blk, obf in zip(tr.layers, orig_block_fwds):
                blk.forward = obf  # type: ignore[method-assign]

    @torch.no_grad()
    def generate(
        self,
        images: list[Image.Image],
        prompt: str,
        *,
        image_hashes: list[str] | None = None,
        negative_prompt: str = OMNIGEN2_DEFAULT_NEG_PROMPT,
        schedule: ArmSchedule | None = None,
        num_inference_steps: int = OMNIGEN2_NUM_STEPS,
        supply_mode: Literal["native", "resident", "sync_h2d_bf16", "async_h2d_bf16", "async_h2d_int8"] = "native",
        cross_bank: PreRopeOmniGen2KVBank | None = None,
        capture_cross_calls: tuple[int, ...] | frozenset[int] = (),
        capture_dtype: Literal["bf16", "int8"] = "int8",
        packed_int8: bool = True,
        frontend_cache: OmniGen2ZeroDriftFrontendCache | None = None,
        use_c1_cache: bool = False,
        use_c2_vit_cache: bool = False,
        populate_frontend_cache: bool = False,
        capture_sketch_step: int | None = None,
        capture_sketch_layers: tuple[int, ...] = OMNIGEN2_PROBE_LAYERS,
        capture_sketch_pool_stride: int = 4,
        online_observer: GpuOnlineDriftObserver | None = None,
        online_anchor_banks: list[PreRopeOmniGen2KVBank] | None = None,
        noisy_ffn_ctrl: WholeSiteNoisyFFNController | None = None,
        late_cfg_cfg: LateCFGExtrapolationConfig | None = None,
        seed: int = 0,
        uninstrumented: bool = False,
        height: int | None = None,
        width: int | None = None,
        preserve_native_ref_res: bool = False,
    ) -> tuple[Image.Image | None, PreRopeOmniGen2KVBank | None, dict[str, Any]]:
        from .native_resolution import align_native_wh, resolve_native_canvas

        req_t0 = time.perf_counter()
        dev = self.pipe.device
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        if preserve_native_ref_res:
            nat_w, nat_h = resolve_native_canvas(images, multiple_of=16, max_area=None)
            out_w = int(width) if width is not None else int(nat_w)
            out_h = int(height) if height is not None else int(nat_h)
            out_w = max(16, (out_w // 16) * 16)
            out_h = max(16, (out_h // 16) * 16)
            proc_imgs = [
                self._ensure_div16_rgb(im, *align_native_wh(im.size[0], im.size[1], multiple_of=16, max_area=None))
                for im in images
            ]
        else:
            out_w = int(width) if width is not None else int(self.width)
            out_h = int(height) if height is not None else int(self.height)
            proc_imgs = [self._ensure_div16_rgb(im, out_w, out_h) for im in images]
        hashes = image_hashes if image_hashes is not None else [rgb_sha256(im) for im in proc_imgs]
        k_refs = len(proc_imgs)
        eff_sched = schedule if schedule is not None else build_omnigen2_schedule("Native", k_refs, steps=num_inference_steps)

        ref_latents, vae_enc_s = self._encode_ref_latents(
            proc_imgs,
            hashes,
            frontend_cache=frontend_cache,
            use_c1_cache=use_c1_cache,
            populate_frontend_cache=populate_frontend_cache,
        )
        pos_embeds, pos_mask, mllm_pos_s = self._encode_mllm_conditioning(
            prompt,
            proc_imgs,
            hashes,
            frontend_cache=frontend_cache,
            use_c2_vit_cache=use_c2_vit_cache,
            populate_frontend_cache=populate_frontend_cache,
            target_height=out_h,
        )
        # Negative prompt is pure-text (kept separate from C2 ViT hash cache)
        neg_key = str(negative_prompt)
        if use_c2_vit_cache and frontend_cache is not None and neg_key in frontend_cache._neg_embeds:
            neg_embeds = frontend_cache._neg_embeds[neg_key].to(dev)
            neg_mask = torch.ones((1, int(neg_embeds.shape[1])), dtype=torch.bool, device=dev)
            mllm_neg_s = 0.0
        else:
            neg_embeds, neg_mask, mllm_neg_s = self._encode_mllm_conditioning(
                negative_prompt,
                None,
                None,
                frontend_cache=None,
                use_c2_vit_cache=False,
                populate_frontend_cache=False,
                target_height=out_h,
            )
            if (use_c2_vit_cache or populate_frontend_cache) and frontend_cache is not None:
                frontend_cache._neg_embeds[neg_key] = neg_embeds.detach()

        mllm_s = mllm_pos_s + mllm_neg_s
        frontend_s = time.perf_counter() - req_t0

        p = int(self.model.config.patch_size)
        n_tok_gen = (out_h // (8 * p)) * (out_w // (8 * p))
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=dev, num_tokens=n_tok_gen)
        timesteps = self.pipe.scheduler.timesteps

        gen = torch.Generator(device=dev).manual_seed(int(seed))
        latents = torch.randn((1, 16, out_h // 8, out_w // 8), generator=gen, device=dev, dtype=torch.bfloat16)

        cap_set = frozenset(int(c) for c in capture_cross_calls)
        capture_bank = (
            PreRopeOmniGen2KVBank(
                payload_dtype=capture_dtype,
                group_size=OMNIGEN2_GROUP_SIZE,
                pin_memory=(dev.type == "cuda"),
                packed_int8=bool(packed_int8),
                n_layers=self.n_layers,
                capture_calls=tuple(sorted(cap_set)),
                ref_sha_by_k={k: str(hashes[k]) for k in range(k_refs)},
                source_ref_hashes=tuple(str(h) for h in hashes),
                bank_version=compute_bank_version(hashes, tuple(sorted(cap_set)), capture_dtype),
            )
            if (not uninstrumented and cap_set)
            else None
        )
        capture_stream = torch.cuda.Stream(device=dev, priority=-1) if (capture_bank is not None and dev.type == "cuda") else None
        eff_sk_step = capture_sketch_step
        eff_sk_layers = tuple(int(x) for x in capture_sketch_layers)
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
                n_refs=k_refs,
                ref_sha_by_k={k: str(hashes[k]) for k in range(k_refs)},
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

        proactive_within_steps: frozenset[int] = frozenset()
        if not uninstrumented and online_observer is not None:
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
                ocfg_refresh = {int(r) for r in (getattr(ocfg, "refresh_steps", ()) or ())}
                if any(h > 0 for h in h_vals) or ocfg_refresh:
                    cand_starts = [int(ocfg.reuse_start_cross)]
                    t_starts = getattr(ocfg, "tiered_start_steps", None)
                    if t_starts:
                        cand_starts.extend(int(x) for x in t_starts)
                    late25_s = (
                        OMNIGEN2_LATE25_START_STEP
                        if int(num_inference_steps) == OMNIGEN2_NUM_STEPS
                        else max(pstep + 1, (3 * int(num_inference_steps)) // 4)
                    )
                    cand_starts.append(late25_s)
                    if any(max(0, st - 1) == pstep or (st <= pstep and pstep in ocfg_refresh) for st in cand_starts):
                        proactive_within_steps = frozenset({pstep})

        if noisy_ffn_ctrl is not None:
            noisy_ffn_ctrl.reset_request()
        late_cfg_state = LateCFGExtrapolationState(late_cfg_cfg) if late_cfg_cfg is not None else None

        ref_tok_list = [(int(rl.shape[1]) // p) * (int(rl.shape[2]) // p) for rl in ref_latents]
        max_pos_seq = max(int(pos_embeds.shape[1]), int(neg_embeds.shape[1])) + n_tok_gen + sum(ref_tok_list)

        has_cross_planned = any(
            eff_sched.actions[s][b][k] == "cross"
            for s in range(eff_sched.steps)
            for b in range(eff_sched.branches)
            for k in range(k_refs)
        )
        resident_bank: dict[tuple[int, int, int], Any] = {}
        resident_preload_s = 0.0
        if not uninstrumented and supply_mode == "resident" and cross_bank is not None and has_cross_planned:
            t_r0 = time.perf_counter()
            needed_keys = {
                (src_call, l_i, rk)
                for s in range(eff_sched.steps)
                for b in range(eff_sched.branches)
                for l_i in range(self.n_layers)
                for rk, kind, src_call in eff_sched.cached_refs_for_call(s * eff_sched.branches + b, l_i)
                if kind == "cross"
            }
            for k_ent in needed_keys:
                if k_ent in cross_bank.entries:
                    val = cross_bank.entries[k_ent]
                    resident_bank[k_ent] = val.to(dev) if isinstance(val, PreRopeInt8KV) else (val[0].to(dev), val[1].to(dev))
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            resident_preload_s = time.perf_counter() - t_r0

        slot_pool: LastReaderSlotPool | None = None
        ring_buf: BoundedPinnedRingBuffer | None = None
        if not uninstrumented and has_cross_planned and supply_mode in ("resident", "async_h2d_bf16", "async_h2d_int8"):
            slot_pool = LastReaderSlotPool((1, max_pos_seq + 16, self.kv_heads, self.head_dim), n_slots=2, dtype=torch.bfloat16, device=dev)
            if supply_mode in ("async_h2d_bf16", "async_h2d_int8") and ref_tok_list:
                ring_buf = BoundedPinnedRingBuffer(
                    max_tokens=max(ref_tok_list),
                    heads=self.kv_heads,
                    head_dim=self.head_dim,
                    mode=("int8" if supply_mode == "async_h2d_int8" else "bf16"),
                    group_size=OMNIGEN2_GROUP_SIZE,
                    n_slots=max(8, 2 * k_refs + 2),
                    device=dev,
                    packed_int8=(bool(packed_int8) if supply_mode == "async_h2d_int8" else False),
                )

        use_triton_flag = triton_available() and dev.type == "cuda"
        online_decision: OnlineDecision | None = None
        final_sched = eff_sched
        actual_within_captures: list[list[int]] = []
        actual_within_origins_read: list[int] = []
        actual_cross_origins_read: list[int] = []

        t_den0 = time.perf_counter()
        if uninstrumented:
            try:
                for t in timesteps:
                    tv = t.expand(1)
                    pred_text = self.model(
                        latents, tv, pos_embeds, self.pipe.freqs_cis, pos_mask, ref_image_hidden_states=[ref_latents]
                    )
                    in_cfg = self.cfg_range[0] <= float(t.item()) <= self.cfg_range[1]
                    if in_cfg and self.text_guidance_scale > 1.0:
                        if ref_latents and self.image_guidance_scale > 1.0:
                            pred_ref = self.model(
                                latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=[ref_latents]
                            )
                            pred_unc = self.model(
                                latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None
                            )
                            pred = pred_unc + self.image_guidance_scale * (pred_ref - pred_unc) + self.text_guidance_scale * (pred_text - pred_ref)
                        else:
                            pred_unc = self.model(
                                latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None
                            )
                            pred = pred_unc + self.text_guidance_scale * (pred_text - pred_unc)
                    else:
                        pred = pred_text
                    latents = self.pipe.scheduler.step(pred, t, latents, return_dict=False)[0]
            finally:
                if noisy_ffn_ctrl is not None:
                    noisy_ffn_ctrl.clear()
                if late_cfg_state is not None:
                    late_cfg_state.clear()

            # Exact native MAC reference
            c_m = per_ref_omnigen2_call_macs(
                self.model, n_text=int(pos_embeds.shape[1]), n_noisy=n_tok_gen, ref_tokens=ref_tok_list, fresh_refs=list(range(k_refs)), has_refs=True
            )
            r_m = per_ref_omnigen2_call_macs(
                self.model, n_text=int(neg_embeds.shape[1]), n_noisy=n_tok_gen, ref_tokens=ref_tok_list, fresh_refs=list(range(k_refs)), has_refs=True
            )
            u_m = per_ref_omnigen2_call_macs(
                self.model, n_text=int(neg_embeds.shape[1]), n_noisy=n_tok_gen, ref_tokens=ref_tok_list, fresh_refs=(), has_refs=False
            )
            th_nat = num_inference_steps * (c_m["total"] + r_m["total"] + u_m["total"])
            th_meth = th_nat
            h2d_bytes = 0
            h2d_wait_s = 0.0
            ring_stats = None
        else:
            ctx = _OmniGen2RunCtx(
                schedule=eff_sched,
                supply_mode=supply_mode,
                cross_bank=cross_bank,
                capture_bank=capture_bank,
                capture_calls=cap_set,
                use_triton=use_triton_flag,
                packed_int8=bool(packed_int8),
                capture_sketch_bank=capture_sketch_bank,
                online_observer=online_observer,
                proactive_within_capture_steps=proactive_within_steps,
                noisy_ffn_ctrl=noisy_ffn_ctrl,
                resident_gpu_bank=resident_bank,
                ring_buf=ring_buf,
                slot_pool=slot_pool,
                capture_stream=capture_stream,
                q_heads=self.q_heads,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
            )
            try:
                with self._installed(ctx):
                    for s_i, t in enumerate(timesteps):
                        tv = t.expand(1)
                        pred_text = self.model(
                            latents, tv, pos_embeds, self.pipe.freqs_cis, pos_mask, ref_image_hidden_states=[ref_latents]
                        )
                        in_cfg = self.cfg_range[0] <= float(t.item()) <= self.cfg_range[1]
                        if in_cfg and self.text_guidance_scale > 1.0:
                            if ref_latents and self.image_guidance_scale > 1.0:
                                can_late_cfg = (
                                    late_cfg_state is not None
                                    and late_cfg_state.should_skip_step(s_i, len(timesteps))
                                )
                                skip_b1 = bool(can_late_cfg and late_cfg_state is not None and late_cfg_state.last_neg_vel is not None)
                                skip_b2 = bool(
                                    can_late_cfg
                                    and late_cfg_state is not None
                                    and late_cfg_state.cfg.omnigen2_skip_mode == "both_uncond"
                                    and late_cfg_state.last_full_uncond_vel is not None
                                )

                                if skip_b1:
                                    assert late_cfg_state is not None
                                    ctx.call += 1
                                    b1_call = ctx.call
                                    neg_n_txt = int(neg_embeds.shape[1])
                                    nat_b1_sig = (True, neg_n_txt, n_tok_gen, tuple(range(k_refs)), ())
                                    if nat_b1_sig not in ctx.mac_cache:
                                        ctx.mac_cache[nat_b1_sig] = per_ref_omnigen2_call_macs(
                                            self.model,
                                            n_text=neg_n_txt,
                                            n_noisy=n_tok_gen,
                                            ref_tokens=ref_tok_list,
                                            fresh_refs=list(range(k_refs)),
                                            has_refs=True,
                                        )
                                    nat_b1_macs = int(ctx.mac_cache[nat_b1_sig]["total"])
                                    retired_b1 = tuple(sorted(ctx.schedule.retired_refs_for_call(b1_call)))
                                    always_reused_b1 = set(range(k_refs))
                                    for l_i in range(self.n_layers):
                                        re_ids_b1 = {rk for rk, _, _ in ctx.schedule.cached_refs_for_call(b1_call, l_i)}
                                        always_reused_b1 &= re_ids_b1
                                    fresh_b1 = tuple(
                                        k for k in range(k_refs) if k not in always_reused_b1 and k not in retired_b1
                                    )
                                    meth_b1_sig = (True, neg_n_txt, n_tok_gen, fresh_b1, retired_b1)
                                    if meth_b1_sig not in ctx.mac_cache:
                                        ctx.mac_cache[meth_b1_sig] = per_ref_omnigen2_call_macs(
                                            self.model,
                                            n_text=neg_n_txt,
                                            n_noisy=n_tok_gen,
                                            ref_tokens=ref_tok_list,
                                            fresh_refs=list(fresh_b1),
                                            retired_refs=list(retired_b1),
                                            has_refs=True,
                                        )
                                    omitted_b1_macs = int(ctx.mac_cache[meth_b1_sig]["total"])
                                    ctx.theoretical_native += nat_b1_macs
                                    ctx.theoretical_method += omitted_b1_macs
                                    pred_ref = late_cfg_state.extrapolate_neg(
                                        pred_text,
                                        step_idx=s_i,
                                        branch_name="img_uncond",
                                        omitted_macs=omitted_b1_macs,
                                    )
                                else:
                                    pred_ref = self.model(
                                        latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=[ref_latents]
                                    )

                                unc_m = per_ref_omnigen2_call_macs(
                                    self.model, n_text=int(neg_embeds.shape[1]), n_noisy=n_tok_gen, ref_tokens=ref_tok_list, fresh_refs=(), has_refs=False
                                )
                                unc_macs = int(unc_m["total"])
                                ctx.theoretical_native += unc_macs
                                ctx.theoretical_method += unc_macs
                                if skip_b2:
                                    assert late_cfg_state is not None
                                    pred_unc = late_cfg_state.extrapolate_full_uncond(
                                        pred_text,
                                        step_idx=s_i,
                                        branch_name="full_uncond",
                                        omitted_macs=unc_macs,
                                    )
                                else:
                                    pred_unc = self.model(
                                        latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None
                                    )

                                if late_cfg_state is not None and not skip_b1 and not skip_b2:
                                    late_cfg_state.record_velocities(pred_text, neg=pred_ref, full_uncond=pred_unc)
                                pred = pred_unc + self.image_guidance_scale * (pred_ref - pred_unc) + self.text_guidance_scale * (pred_text - pred_ref)
                            else:
                                unc_m = per_ref_omnigen2_call_macs(
                                    self.model, n_text=int(neg_embeds.shape[1]), n_noisy=n_tok_gen, ref_tokens=ref_tok_list, fresh_refs=(), has_refs=False
                                )
                                unc_macs = int(unc_m["total"])
                                ctx.theoretical_native += unc_macs
                                ctx.theoretical_method += unc_macs
                                skip_b2 = bool(
                                    late_cfg_state is not None
                                    and late_cfg_state.should_skip_step(s_i, len(timesteps))
                                    and late_cfg_state.last_full_uncond_vel is not None
                                )
                                if skip_b2:
                                    assert late_cfg_state is not None
                                    pred_unc = late_cfg_state.extrapolate_full_uncond(
                                        pred_text,
                                        step_idx=s_i,
                                        branch_name="full_uncond",
                                        omitted_macs=unc_macs,
                                    )
                                else:
                                    pred_unc = self.model(
                                        latents, tv, neg_embeds, self.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None
                                    )
                                    if late_cfg_state is not None:
                                        late_cfg_state.record_velocities(pred_text, full_uncond=pred_unc)
                                pred = pred_unc + self.text_guidance_scale * (pred_text - pred_unc)
                        else:
                            pred = pred_text
                        latents = self.pipe.scheduler.step(pred, t, latents, return_dict=False)[0]

                        if online_observer is not None and s_i == online_observer.probe_step and online_decision is None:
                            online_decision = online_observer.finalize_and_decide()
                            if online_anchor_banks and 0 <= online_decision.selected_anchor_idx < len(online_anchor_banks):
                                ctx.cross_bank = online_anchor_banks[online_decision.selected_anchor_idx]
                            online_decision = _sanitize_omnigen2_decision_against_bank(
                                online_decision,
                                ctx.cross_bank,
                                ref_tok_list,
                                online_observer.cfg.mode,
                                current_hashes=hashes,
                                guard_policy=online_observer.cfg.structural_guard_policy,
                            )
                            online_observer.decision = online_decision
                            ctx.schedule = mutate_omnigen2_schedule_from_decision(eff_sched, online_decision, online_observer.cfg)
                            if online_anchor_banks is not None and online_decision.fallback_mode != "full_fresh":
                                ctx.capture_calls = frozenset()
                            has_active_cross = (
                                bool(online_decision.reuse_refs)
                                and online_decision.fallback_mode != "full_fresh"
                                and online_observer.cfg.mode == "cross"
                                and ctx.cross_bank is not None
                            )
                            if has_active_cross and supply_mode in ("resident", "async_h2d_bf16", "async_h2d_int8"):
                                if ctx.slot_pool is None:
                                    ctx.slot_pool = LastReaderSlotPool(
                                        (1, max_pos_seq + 16, self.kv_heads, self.head_dim), n_slots=2, dtype=torch.bfloat16, device=dev
                                    )
                                if supply_mode in ("async_h2d_bf16", "async_h2d_int8") and ctx.ring_buf is None and ref_tok_list:
                                    ctx.ring_buf = BoundedPinnedRingBuffer(
                                        max_tokens=max(ref_tok_list),
                                        heads=self.kv_heads,
                                        head_dim=self.head_dim,
                                        mode=("int8" if supply_mode == "async_h2d_int8" else "bf16"),
                                        group_size=OMNIGEN2_GROUP_SIZE,
                                        n_slots=max(8, 2 * k_refs + 2),
                                        device=dev,
                                        packed_int8=(bool(packed_int8) if supply_mode == "async_h2d_int8" else False),
                                    )
                                if supply_mode == "resident" and not ctx.resident_gpu_bank and ctx.cross_bank is not None:
                                    tr0 = time.perf_counter()
                                    needed_keys = {
                                        (src_call, l_i, rk)
                                        for s in range(ctx.schedule.steps)
                                        for b in range(ctx.schedule.branches)
                                        for l_i in range(self.n_layers)
                                        for rk, kind, src_call in ctx.schedule.cached_refs_for_call(s * ctx.schedule.branches + b, l_i)
                                        if kind == "cross"
                                    }
                                    for ek in needed_keys:
                                        if ek in ctx.cross_bank.entries:
                                            vv = ctx.cross_bank.entries[ek]
                                            ctx.resident_gpu_bank[ek] = (
                                                vv.to(dev) if isinstance(vv, PreRopeInt8KV) else (vv[0].to(dev), vv[1].to(dev))
                                            )
                                    if dev.type == "cuda":
                                        torch.cuda.synchronize(dev)
                                    resident_preload_s += time.perf_counter() - tr0
                    if capture_bank is not None and capture_stream is not None:
                        capture_bank.finalize_stream(capture_stream)
                th_nat = max(1, ctx.theoretical_native)
                th_meth = max(1, ctx.theoretical_method)
                h2d_bytes = (ctx.ring_buf.h2d_bytes if ctx.ring_buf is not None else 0) + ctx.h2d_bytes
                h2d_wait_s = ctx.h2d_sync_wait_s
                ring_stats = ctx.ring_buf.profile_stats() if ctx.ring_buf is not None else None
                final_sched = ctx.schedule
                actual_within_captures = [list(x) for x in sorted(ctx.actual_within_anchor_captures_set)]
                actual_within_origins_read = sorted(ctx.actual_within_origins_read)
                actual_cross_origins_read = sorted(ctx.actual_cross_origins_read)
            finally:
                ctx.within_bank.clear()
                ctx.resident_gpu_bank.clear()
                if noisy_ffn_ctrl is not None:
                    noisy_ffn_ctrl.clear()
                if late_cfg_state is not None:
                    late_cfg_state.clear()
            if capture_bank is not None:
                capture_bank.group_sizes = [n_tok_gen] + list(ref_tok_list)

        omitted_ffn_macs = int(noisy_ffn_ctrl.omitted_ffn_macs) if noisy_ffn_ctrl is not None else 0
        omitted_late_cfg_macs = int(late_cfg_state.omitted_macs) if late_cfg_state is not None else 0
        eff_th_meth = max(0, int(th_meth) - omitted_ffn_macs - omitted_late_cfg_macs)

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

        action_audit: dict[str, Any] = {
            "n_fresh_steps": int(n_fresh_steps),
            "n_within_steps": int(n_within_steps),
            "n_cross_steps": int(n_cross_steps),
            "n_refresh_steps": int(n_refresh_steps),
            "n_fresh_calls": int(n_fresh_calls),
            "n_within_calls": int(n_within_calls),
            "n_cross_calls": int(n_cross_calls),
            "actual_within_anchor_captures": actual_within_captures,
            "actual_within_origins_read": actual_within_origins_read,
            "actual_cross_origins_read": actual_cross_origins_read,
            "noisy_ffn_audit": noisy_ffn_ctrl.audit_dict() if noisy_ffn_ctrl is not None else None,
            "late_cfg_audit": late_cfg_state.audit_dict() if late_cfg_state is not None else None,
            "n_noisy_skipped_sites": len(noisy_ffn_ctrl.executed_skip_sites) if noisy_ffn_ctrl is not None else 0,
            "n_noisy_skipped_blocks": 0,
            "n_late_cfg_skipped_steps": len(late_cfg_state.executed_skipped_steps) if late_cfg_state is not None else 0,
        }

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        denoise_s = time.perf_counter() - t_den0

        t_dec0 = time.perf_counter()
        shift = float(getattr(self.pipe.vae.config, "shift_factor", 0.0) or 0.0)
        scale = float(getattr(self.pipe.vae.config, "scaling_factor", 1.0) or 1.0)
        dec = self.pipe.vae.decode((latents / scale) + shift, return_dict=False)[0]
        arr = ((dec[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        out_img = Image.fromarray(arr).convert("RGB")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        vae_dec_s = time.perf_counter() - t_dec0
        tot_s = time.perf_counter() - req_t0

        peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return out_img, capture_bank, {
            "rgb_sha256": rgb_sha256(out_img),
            "supply_mode": supply_mode,
            "timings": {
                "vae_encode_s": vae_enc_s,
                "mllm_encode_s": mllm_s,
                "frontend_s": frontend_s,
                "denoise_s": denoise_s,
                "resident_preload_s": resident_preload_s,
                "vae_decode_s": vae_dec_s,
                "total_request_s": tot_s,
                "h2d_sync_wait_s": h2d_wait_s,
            },
            "tokens": {
                "n_txt_tokens": int(pos_embeds.shape[1]),
                "n_out_tokens": n_tok_gen,
                "per_ref_tokens": ref_tok_list,
                "n_ref_tokens": sum(ref_tok_list),
            },
            "geometry": {
                "resolution_mode": "native" if preserve_native_ref_res else str(out_h),
                "target_hw": [int(out_h), int(out_w)],
                "ref_sizes_wh": [list(im.size) for im in proc_imgs],
            },
            "theoretical_native_macs": th_nat,
            "theoretical_method_macs": eff_th_meth,
            "theoretical_macs_speedup": float(th_nat) / float(eff_th_meth) if eff_th_meth else 1.0,
            "action_audit": action_audit,
            "h2d_bytes": int(h2d_bytes),
            "ring_profile": ring_stats,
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
                    "total_probe_ms": online_decision.total_probe_ms,
                    "structural_guard": online_decision.structural_guard,
                }
                if online_decision is not None
                else None
            ),
            "structural_guard": (online_decision.structural_guard if online_decision is not None else None),
            "peak_vram_mib": peak_vram_mib,
        }


# ---------------------------------------------------------------------------
# Strictly Naive Pure-PyTorch External Baselines & Orthogonal Composition
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def install_omnigen2_teacache(
    transformer: Any,
    tr_mod: Any,
    *,
    rel_l1_thresh: float = 0.2,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    num_steps: int = OMNIGEN2_NUM_STEPS,
    branches_per_step: int = 3,
):
    """Attach pure-PyTorch CFG-branch-aware TeaCache to OmniGen2Transformer2DModel.forward."""
    orig_fwd = transformer.forward
    rescale_fn = np.poly1d(list(coefficients))
    stats = TeaCacheStats(model="omnigen2", rel_l1_thresh=float(rel_l1_thresh))
    branch_calls: dict[str, int] = {}
    call_counter = {"n": 0}

    def tc_forward(
        hidden_states: Any,
        timestep: torch.Tensor,
        text_hidden_states: torch.Tensor,
        freqs_cis: list[torch.Tensor],
        text_attention_mask: torch.Tensor,
        ref_image_hidden_states: Any = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = False,
    ):
        branch = f"b{call_counter['n'] % max(1, int(branches_per_step))}"
        call_counter["n"] += 1
        state = stats.branches.setdefault(branch, TeaCacheBranchState())
        branch_calls[branch] = branch_calls.get(branch, 0) + 1

        is_tensor_in = isinstance(hidden_states, torch.Tensor)
        hs_list = [h for h in hidden_states] if is_tensor_in else list(hidden_states)
        device = hs_list[0].device

        temb, txt_emb = transformer.time_caption_embed(timestep, text_hidden_states, hs_list[0].dtype)
        (
            pad_hs,
            pad_ref_hs,
            img_mask,
            ref_img_mask,
            l_eff_ref_len,
            l_eff_img_len,
            ref_img_sizes,
            img_sizes,
        ) = transformer.flat_and_pad_to_seq(hs_list, ref_image_hidden_states)
        ctx_rot, ref_rot, noi_rot, full_rot, enc_seq_lens, seq_lens = transformer.rope_embedder(
            freqs_cis, text_attention_mask, l_eff_ref_len, l_eff_img_len, ref_img_sizes, img_sizes, device
        )
        for cl in transformer.context_refiner:
            txt_emb = cl(txt_emb, text_attention_mask, ctx_rot)
        comb_img = transformer.img_patch_embed_and_refine(
            pad_hs, pad_ref_hs, img_mask, ref_img_mask, noi_rot, ref_rot, l_eff_ref_len, l_eff_img_len, temb
        )
        max_seq_len = max(seq_lens)
        attn_mask = pad_hs.new_zeros(len(hs_list), max_seq_len, dtype=torch.bool)
        joint_hs = pad_hs.new_zeros(len(hs_list), max_seq_len, transformer.config.hidden_size)
        for i, (esl, sl) in enumerate(zip(enc_seq_lens, seq_lens)):
            attn_mask[i, :sl] = True
            joint_hs[i, :esl] = txt_emb[i, :esl]
            joint_hs[i, esl:sl] = comb_img[i, : sl - esl]

        blk0 = transformer.layers[0]
        mod_inp, _, _, _ = blk0.norm1(joint_hs, temb) if blk0.modulation else (blk0.norm1(joint_hs), None, None, None)
        n_tail = int(l_eff_img_len[0]) if l_eff_img_len else 0
        mod_cmp = mod_inp[:, -n_tail:] if 0 < n_tail < mod_inp.shape[1] else mod_inp
        should_compute = _should_compute_teacache(
            state, mod_cmp, rescale_fn=rescale_fn, rel_l1_thresh=rel_l1_thresh, total_steps=num_steps
        )
        if not should_compute and state.prev_residual is not None and tuple(state.prev_residual.shape) == tuple(joint_hs.shape):
            joint_hs = joint_hs + state.prev_residual
        else:
            ori = joint_hs.clone()
            for layer in transformer.layers:
                joint_hs = layer(joint_hs, attn_mask, full_rot, temb)
            state.prev_residual = (joint_hs - ori).detach()

        state.prev_modulated_input = mod_cmp.detach()
        state.cnt += 1

        joint_hs = transformer.norm_out(joint_hs, temb)
        p = int(transformer.config.patch_size)
        outs = []
        for i, ((h_s, w_s), im_l, sl) in enumerate(zip(img_sizes, l_eff_img_len, seq_lens)):
            outs.append(
                tr_mod.rearrange(
                    joint_hs[i][sl - im_l : sl], "(h w) (p1 p2 c) -> c (h p1) (w p2)", h=h_s // p, w=w_s // p, p1=p, p2=p
                )
            )
        out_res = torch.stack(outs, dim=0) if is_tensor_in else outs
        return out_res if not return_dict else tr_mod.Transformer2DModelOutput(sample=out_res)

    transformer.forward = tc_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_fwd


@contextlib.contextmanager
def install_omnigen2_cachedit(
    transformer: Any,
    tr_mod: Any,
    *,
    cfg_spec: DBCacheConfig,
    num_steps: int = OMNIGEN2_NUM_STEPS,
    branches_per_step: int = 3,
    force_compute_steps: frozenset[int] = frozenset(),
    active_sig_fn: Callable[[], Any] | None = None,
    noisy_tail_tokens_fn: Callable[[], int | None] | None = None,
    on_skip_callback: Callable[[], None] | None = None,
):
    """Attach strictly naive DBCache onto OmniGen2Transformer2DModel (can wrap native or SCA)."""
    orig_fwd = transformer.forward
    n_blocks = len(transformer.layers)
    fn = max(1, min(int(cfg_spec.fn_blocks), max(1, n_blocks - 1)))
    bn = max(0, min(int(cfg_spec.bn_blocks), max(0, n_blocks - fn)))
    eff_cfg = DBCacheConfig(
        fn_blocks=fn,
        bn_blocks=bn,
        max_warmup_steps=int(cfg_spec.max_warmup_steps),
        max_continuous_cached_steps=int(cfg_spec.max_continuous_cached_steps),
        residual_diff_threshold=float(cfg_spec.residual_diff_threshold),
    )
    stats = DBCacheStats(model="omnigen2", config=eff_cfg, total_blocks=n_blocks)
    branch_map: dict[str, dict[str, Any]] = {}
    call_counter = {"n": 0}

    # Wrap only if caller didn't already wrap SCA (check if _active_ctx exists outside or standard forward)
    def db_forward(
        hidden_states: Any,
        timestep: torch.Tensor,
        text_hidden_states: torch.Tensor,
        freqs_cis: list[torch.Tensor],
        text_attention_mask: torch.Tensor,
        ref_image_hidden_states: Any = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = False,
    ):
        b_idx = call_counter["n"] % max(1, int(branches_per_step))
        branch = f"b{b_idx}"
        call_counter["n"] += 1
        state = stats.branches.setdefault(branch, stats.branches.get(branch) or __import__("h20_suite.naive_baselines", fromlist=["DBCacheBranchState"]).DBCacheBranchState())
        if active_sig_fn is not None:
            cs = active_sig_fn()
            if state.last_active_sig is not None and cs != state.last_active_sig:
                state.prev_fn_residual = None
                state.cached_mn_hs_res = None
                state.continuous_cached = 0
            state.last_active_sig = cs

        is_tensor_in = isinstance(hidden_states, torch.Tensor)
        hs_list = [h for h in hidden_states] if is_tensor_in else list(hidden_states)
        device = hs_list[0].device

        temb, txt_emb = transformer.time_caption_embed(timestep, text_hidden_states, hs_list[0].dtype)
        (
            pad_hs,
            pad_ref_hs,
            img_mask,
            ref_img_mask,
            l_eff_ref_len,
            l_eff_img_len,
            ref_img_sizes,
            img_sizes,
        ) = transformer.flat_and_pad_to_seq(hs_list, ref_image_hidden_states)
        ctx_rot, ref_rot, noi_rot, full_rot, enc_seq_lens, seq_lens = transformer.rope_embedder(
            freqs_cis, text_attention_mask, l_eff_ref_len, l_eff_img_len, ref_img_sizes, img_sizes, device
        )
        for cl in transformer.context_refiner:
            txt_emb = cl(txt_emb, text_attention_mask, ctx_rot)
        comb_img = transformer.img_patch_embed_and_refine(
            pad_hs, pad_ref_hs, img_mask, ref_img_mask, noi_rot, ref_rot, l_eff_ref_len, l_eff_img_len, temb
        )
        max_seq_len = max(seq_lens)
        attn_mask = pad_hs.new_zeros(len(hs_list), max_seq_len, dtype=torch.bool)
        joint_hs = pad_hs.new_zeros(len(hs_list), max_seq_len, transformer.config.hidden_size)
        for i, (esl, sl) in enumerate(zip(enc_seq_lens, seq_lens)):
            attn_mask[i, :sl] = True
            joint_hs[i, :esl] = txt_emb[i, :esl]
            joint_hs[i, esl:sl] = comb_img[i, : sl - esl]

        orig = joint_hs
        for idx_b in range(fn):
            joint_hs = transformer.layers[idx_b](joint_hs, attn_mask, full_rot, temb)
        fn_res = joint_hs - orig
        ntail = int(l_eff_img_len[0]) if noisy_tail_tokens_fn is None else noisy_tail_tokens_fn()
        fn_res_cmp = fn_res[:, -int(ntail) :] if (ntail is not None and 0 < int(ntail) <= fn_res.shape[1]) else fn_res

        has_cache = state.cached_mn_hs_res is not None and tuple(state.cached_mn_hs_res.shape) == tuple(joint_hs.shape)
        if state.cnt in force_compute_steps:
            state.total_calls += 1
            state.continuous_cached = 0
            should_compute = True
        else:
            should_compute = _should_compute_dbcache(state, fn_res_cmp, cfg=eff_cfg, total_steps=num_steps)

        mid_end = n_blocks - bn
        if not should_compute and has_cache:
            assert state.cached_mn_hs_res is not None
            joint_hs = joint_hs + state.cached_mn_hs_res
            if on_skip_callback is not None:
                on_skip_callback()
        else:
            j0 = joint_hs
            for idx_b in range(fn, mid_end):
                joint_hs = transformer.layers[idx_b](joint_hs, attn_mask, full_rot, temb)
            state.cached_mn_hs_res = (joint_hs - j0).detach()
            state.prev_fn_residual = fn_res_cmp.detach()

        for idx_b in range(mid_end, n_blocks):
            joint_hs = transformer.layers[idx_b](joint_hs, attn_mask, full_rot, temb)
        state.cnt += 1

        joint_hs = transformer.norm_out(joint_hs, temb)
        p = int(transformer.config.patch_size)
        outs = []
        for i, ((h_s, w_s), im_l, sl) in enumerate(zip(img_sizes, l_eff_img_len, seq_lens)):
            outs.append(
                tr_mod.rearrange(
                    joint_hs[i][sl - im_l : sl], "(h w) (p1 p2 c) -> c (h p1) (w p2)", h=h_s // p, w=w_s // p, p1=p, p2=p
                )
            )
        out_res = torch.stack(outs, dim=0) if is_tensor_in else outs
        return out_res if not return_dict else tr_mod.Transformer2DModelOutput(sample=out_res)

    transformer.forward = db_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_fwd


@contextlib.contextmanager
def install_omnigen2_toca(
    transformer: Any,
    tr_mod: Any,
    *,
    cfg_spec: ToCaConfig,
    branches_per_step: int = 3,
):
    """Pure-PyTorch ToCa matching install_qwen_toca: skip blk.attn and run FFN only on selected fresh tokens."""
    del tr_mod
    orig_fwd = transformer.forward
    orig_layers = [blk.forward for blk in transformer.layers]
    stats = ToCaStats(model="omnigen2", config=cfg_spec)
    w_steps = cfg_spec.effective_warmup_steps()
    state: dict[str, Any] = {
        "call_counter": 0,
        "step_by_branch": {},
        "cur_branch": "b0",
        "cur_step": 0,
        "n_txt": 0,
    }

    def _make_layer_fwd(layer_idx: int, blk: Any):
        def _lf(
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor,
            image_rotary_emb: torch.Tensor,
            temb: torch.Tensor | None = None,
        ) -> torch.Tensor:
            branch = str(state["cur_branch"])
            step = int(state["cur_step"])
            if branch == "b0" and step == 0 and layer_idx == 0:
                stats.record_block_dims(hidden_states.shape[1], hidden_states.shape[2])
            nt = max(0, min(int(state.get("n_txt", 0)), max(0, int(hidden_states.shape[1]) - 1)))
            bstate: ToCaBranchState = stats.branches.setdefault(branch, ToCaBranchState())
            has_cache = (
                layer_idx in bstate.img_attn_cache
                and layer_idx in bstate.mlp_cache
                and tuple(bstate.img_attn_cache[layer_idx].shape) == tuple(hidden_states.shape)
            )
            anchor_step = max(0, w_steps - 1)
            is_full = (
                (step < w_steps)
                or (step >= int(cfg_spec.num_steps) - 1)
                or ((step - anchor_step) % max(1, int(cfg_spec.fresh_threshold)) == 0)
                or not has_cache
            )

            if is_full:
                if blk.modulation:
                    if temb is None:
                        raise ValueError("temb must be provided when modulation is enabled")
                    norm_hs, gate_msa, scale_mlp, gate_mlp = blk.norm1(hidden_states, temb)
                    attn_out = blk.attn(
                        hidden_states=norm_hs,
                        encoder_hidden_states=norm_hs,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                    )
                    norm2_attn = blk.norm2(attn_out)
                    hs_mid = hidden_states + gate_msa.unsqueeze(1).tanh() * norm2_attn
                    mlp_norm_out = blk.ffn_norm2(blk.feed_forward(blk.ffn_norm1(hs_mid) * (1 + scale_mlp.unsqueeze(1))))
                    out = hs_mid + gate_mlp.unsqueeze(1).tanh() * mlp_norm_out
                else:
                    norm_hs = blk.norm1(hidden_states)
                    attn_out = blk.attn(
                        hidden_states=norm_hs,
                        encoder_hidden_states=norm_hs,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                    )
                    norm2_attn = blk.norm2(attn_out)
                    hs_mid = hidden_states + norm2_attn
                    mlp_norm_out = blk.ffn_norm2(blk.feed_forward(blk.ffn_norm1(hs_mid)))
                    out = hs_mid + mlp_norm_out

                bstate.img_attn_cache[layer_idx] = norm2_attn.detach()
                bstate.mlp_cache[layer_idx] = mlp_norm_out.detach()
                bstate.update_prev_tokens(layer_idx, hs_mid[:, nt:] if nt > 0 else hs_mid)
                bstate.reset_freq(layer_idx, hidden_states.shape[0], max(1, hidden_states.shape[1] - nt), hidden_states.device)
                return out

            if blk.modulation:
                if temb is None:
                    raise ValueError("temb must be provided when modulation is enabled")
                emb = blk.norm1.linear(blk.norm1.silu(temb))
                _, gate_msa, scale_mlp, gate_mlp = emb.chunk(4, dim=1)
                hs_mid = hidden_states + gate_msa.unsqueeze(1).tanh() * bstate.img_attn_cache[layer_idx]
            else:
                gate_msa = scale_mlp = gate_mlp = None
                hs_mid = hidden_states + bstate.img_attn_cache[layer_idx]

            hs_img = hs_mid[:, nt:] if nt > 0 else hs_mid
            fresh_idx, real_r = bstate.select_fresh(
                hs_img,
                cfg=cfg_spec,
                step=step,
                layer_idx=layer_idx,
                grid_shapes=None,
            )
            if branch == "b0":
                stats.fresh_ratios_realized.append(real_r)
            if nt > 0:
                txt_idx = torch.arange(nt, dtype=torch.long, device=hs_mid.device).unsqueeze(0).expand(hs_mid.shape[0], -1)
                all_fresh_idx = torch.cat([txt_idx, fresh_idx + nt], dim=1) if fresh_idx.shape[1] > 0 else txt_idx
            else:
                all_fresh_idx = fresh_idx
            if all_fresh_idx.shape[1] > 0:
                gather_idx = all_fresh_idx.unsqueeze(-1).expand(-1, -1, hs_mid.shape[-1])
                hs_fresh = torch.gather(hs_mid, dim=1, index=gather_idx)
                mlp_in = blk.ffn_norm1(hs_fresh)
                if blk.modulation:
                    mlp_in = mlp_in * (1 + scale_mlp.unsqueeze(1))
                mlp_fresh = blk.ffn_norm2(blk.feed_forward(mlp_in))
                mlp_out = bstate.mlp_cache[layer_idx].clone()
                mlp_out.scatter_(dim=1, index=gather_idx, src=mlp_fresh)
                bstate.mlp_cache[layer_idx] = mlp_out.detach()
            else:
                mlp_out = bstate.mlp_cache[layer_idx]

            if blk.modulation:
                return hs_mid + gate_mlp.unsqueeze(1).tanh() * mlp_out
            return hs_mid + mlp_out

        return _lf

    for li, blk in enumerate(transformer.layers):
        blk.forward = _make_layer_fwd(li, blk)

    def _toca_wrap_fwd(
        hidden_states: Any,
        timestep: torch.Tensor,
        text_hidden_states: torch.Tensor,
        freqs_cis: list[torch.Tensor],
        text_attention_mask: torch.Tensor,
        ref_image_hidden_states: Any = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = False,
    ):
        b_idx = state["call_counter"] % max(1, int(branches_per_step))
        branch = f"b{b_idx}"
        state["call_counter"] += 1
        step = state["step_by_branch"].get(branch, 0)
        state["step_by_branch"][branch] = step + 1
        state["cur_branch"] = branch
        state["cur_step"] = step
        state["n_txt"] = int(text_attention_mask[0].sum().item()) if text_attention_mask is not None else 0
        if b_idx == 0:
            anchor_step = max(0, w_steps - 1)
            if (
                step < w_steps
                or step >= int(cfg_spec.num_steps) - 1
                or ((step - anchor_step) % max(1, int(cfg_spec.fresh_threshold)) == 0)
            ):
                stats.full_steps += 1
            else:
                stats.toca_steps += 1
        return orig_fwd(
            hidden_states=hidden_states,
            timestep=timestep,
            text_hidden_states=text_hidden_states,
            freqs_cis=freqs_cis,
            text_attention_mask=text_attention_mask,
            ref_image_hidden_states=ref_image_hidden_states,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )

    transformer.forward = _toca_wrap_fwd
    try:
        yield stats
    finally:
        transformer.forward = orig_fwd
        for blk, olf in zip(transformer.layers, orig_layers):
            blk.forward = olf


def run_omnigen2_teacache(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    rel_l1_thresh: float,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> tuple[Image.Image | None, dict[str, Any]]:
    with install_omnigen2_teacache(
        rt.model, rt.pipe.transformer_mod, rel_l1_thresh=rel_l1_thresh, coefficients=coefficients, num_steps=int(num_inference_steps), branches_per_step=3
    ) as tc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=build_omnigen2_schedule("Native", len(images), steps=int(num_inference_steps)),
            num_inference_steps=int(num_inference_steps),
            seed=seed,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    stats["teacache_stats"] = tc_sum
    skip_frac = float(tc_sum["skip_rate"])
    stats["theoretical_macs_speedup"] = float(1.0 / max(1e-6, 1.0 - skip_frac))
    return img, stats


def run_omnigen2_cachedit(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cfg_spec: DBCacheConfig,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> tuple[Image.Image | None, dict[str, Any]]:
    with install_omnigen2_cachedit(
        rt.model, rt.pipe.transformer_mod, cfg_spec=cfg_spec, num_steps=int(num_inference_steps), branches_per_step=3
    ) as dc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=build_omnigen2_schedule("Native", len(images), steps=int(num_inference_steps)),
            num_inference_steps=int(num_inference_steps),
            seed=seed,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
        )
    dc_sum = dc_stats.summary()
    stats["cachedit_stats"] = dc_sum
    stats["theoretical_macs_speedup"] = float(dc_sum["effective_mac_speedup"])
    return img, stats


def run_omnigen2_toca(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cfg_spec: ToCaConfig,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> tuple[Image.Image | None, dict[str, Any]]:
    with install_omnigen2_toca(
        rt.model, rt.pipe.transformer_mod, cfg_spec=cfg_spec, branches_per_step=3
    ) as tc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=build_omnigen2_schedule("Native", len(images), steps=int(num_inference_steps)),
            num_inference_steps=int(num_inference_steps),
            seed=seed,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    stats["toca_stats"] = tc_sum
    stats["theoretical_macs_speedup"] = float(tc_sum["effective_mac_speedup"])
    return img, stats


@torch.no_grad()
def run_omnigen2_naive_regione(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    negative_prompt: str = OMNIGEN2_DEFAULT_NEG_PROMPT,
    seed: int = 0,
    cfg_spec: RegionEConfig | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Pure-PyTorch RegionE on 28-step OmniGen2 (AVD velocity reuse + region-edited attention, zero custom C1/SCA)."""
    cfg_r = cfg_spec or RegionEConfig(
        num_inference_steps=OMNIGEN2_NUM_STEPS,
        warmup_step=6,
        post_step=2,
        refresh_steps=(16,),
        partition_threshold=0.85,
        cache_threshold=0.03,
        erosion_dilation=True,
        enable_avd=True,
    )
    req_t0 = time.perf_counter()
    dev = rt.pipe.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    proc_imgs = [rt._ensure_div16_rgb(im, rt.width, rt.height) for im in images]
    hashes = image_hashes if image_hashes is not None else [rgb_sha256(im) for im in proc_imgs]
    ref_latents, vae_enc_s = rt._encode_ref_latents(
        proc_imgs, hashes, frontend_cache=None, use_c1_cache=False, populate_frontend_cache=False
    )
    pos_embeds, pos_mask, mllm_pos_s = rt._encode_mllm_conditioning(
        prompt, proc_imgs, hashes, frontend_cache=None, use_c2_vit_cache=False, populate_frontend_cache=False
    )
    neg_embeds, neg_mask, mllm_neg_s = rt._encode_mllm_conditioning(
        negative_prompt, None, None, frontend_cache=None, use_c2_vit_cache=False, populate_frontend_cache=False
    )
    frontend_s = time.perf_counter() - req_t0

    tr = rt.model
    tr_mod = rt.pipe.transformer_mod
    p = int(tr.config.patch_size)
    noisy_h = (rt.height // 8) // p
    noisy_w = (rt.width // 8) // p
    n_noisy = noisy_h * noisy_w
    ref_grids = [((int(rl.shape[1]) // p), (int(rl.shape[2]) // p)) for rl in ref_latents]
    ref_patches = [
        tr_mod.rearrange(rl, "c (h p1) (w p2) -> 1 (h w) (p1 p2 c)", p1=p, p2=p)
        for rl in ref_latents
    ]

    rt.pipe.scheduler.set_timesteps(cfg_r.num_inference_steps, device=dev, num_tokens=n_noisy)
    timesteps = rt.pipe.scheduler.timesteps
    ts_all = rt.pipe.scheduler._timesteps
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    latents = torch.randn((1, 16, rt.height // 8, rt.width // 8), generator=gen, device=dev, dtype=torch.bfloat16)

    partition_step = max(0, int(cfg_r.warmup_step) - 1)
    refresh_set = set(int(s) for s in cfg_r.refresh_steps)
    post_start = max(partition_step + 1, int(cfg_r.num_inference_steps) - int(cfg_r.post_step))

    edited_mask_hw: torch.Tensor | None = None
    edited_ratio = 1.0
    vel_cache: torch.Tensor | None = None
    prev_t = 0.0
    avd_accum = 0.0
    consec_avd_skips = 0
    full_steps_n = 0
    local_steps_n = 0
    avd_hits_n = 0
    branch_kv_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    orig_fwd = tr.forward
    shared_mode: dict[str, Any] = {"action": "none", "branch": "b0", "ed_1d": None, "n_noisy": n_noisy}

    # Wrap joint layers for partial noisy computation when action == 'local'
    orig_layers = [blk.forward for blk in tr.layers]

    def _make_reg_layer(layer_idx: int, orig_lf: Any):
        def _reg_lf(hs: torch.Tensor, attn_mask: torch.Tensor, rot: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
            act = shared_mode["action"]
            br = shared_mode["branch"]
            if act != "local" or shared_mode["ed_1d"] is None or (br, layer_idx) not in branch_kv_cache:
                out = orig_lf(hs, attn_mask, rot, temb)
                if act == "store":
                    nn = int(shared_mode["n_noisy"])
                    branch_kv_cache[(br, layer_idx)] = (hs[:, -nn:].detach().clone(), out[:, -nn:].detach().clone())
                return out

            nn = int(shared_mode["n_noisy"])
            sl = int(hs.shape[1])
            ns = sl - nn
            ed = shared_mode["ed_1d"]
            prefix_pos = torch.arange(0, ns, device=hs.device, dtype=torch.long)
            act_pos = torch.cat([prefix_pos, ns + ed], dim=0)
            out_sub = orig_lf(hs.index_select(1, act_pos), attn_mask.index_select(1, act_pos), rot.index_select(1, act_pos), temb)
            _, prev_out = branch_kv_cache[(br, layer_idx)]
            full_noisy = prev_out.clone()
            full_noisy[:, ed, :] = out_sub[:, ns:]
            branch_kv_cache[(br, layer_idx)] = (hs[:, ns:].detach().clone(), full_noisy.detach().clone())
            return torch.cat([out_sub[:, :ns], full_noisy], dim=1)

        return _reg_lf

    for li, blk in enumerate(tr.layers):
        blk.forward = _make_reg_layer(li, orig_layers[li])

    t_den0 = time.perf_counter()
    try:
        for s_i, t in enumerate(timesteps):
            cur_t = float(t.item())
            in_local_win = (s_i > partition_step) and (s_i < post_start) and (s_i not in refresh_set)
            if in_local_win and edited_mask_hw is not None:
                shared_mode["action"] = "local"
            elif s_i == partition_step or (s_i in refresh_set):
                shared_mode["action"] = "store"
            else:
                shared_mode["action"] = "none"

            compute_step = True
            avd_ratio = 1.0
            if cfg_r.enable_avd and in_local_win and vel_cache is not None and s_i > 0 and (s_i + 1) < len(ts_all):
                prev_dt = max(1e-6, abs(cur_t - prev_t))
                next_dt = abs(float(ts_all[s_i + 1].item()) - cur_t)
                ratio = next_dt / prev_dt
                step_err = max(abs(ratio - 1.0), float(cfg_r.cache_threshold) * 0.5)
                cand_acc = avd_accum + step_err
                if (
                    consec_avd_skips < int(cfg_r.max_consecutive_avd_skips)
                    and abs(ratio - 1.0) <= float(cfg_r.cache_threshold) * 3.0
                    and cand_acc <= float(cfg_r.cache_threshold) * 4.0
                ):
                    avd_accum = cand_acc
                    consec_avd_skips += 1
                    avd_ratio = 1.0
                    compute_step = False
                else:
                    avd_accum = 0.0
                    consec_avd_skips = 0
            else:
                avd_accum = 0.0
                consec_avd_skips = 0

            if not compute_step and vel_cache is not None:
                pred = vel_cache * avd_ratio
                vel_cache = pred.detach()
                avd_hits_n += 1
            else:
                tv = t.expand(1)
                shared_mode["branch"] = "b0"
                pt = tr(latents, tv, pos_embeds, rt.pipe.freqs_cis, pos_mask, ref_image_hidden_states=[ref_latents])
                in_cfg = rt.cfg_range[0] <= cur_t <= rt.cfg_range[1]
                if in_cfg and rt.text_guidance_scale > 1.0:
                    if ref_latents and rt.image_guidance_scale > 1.0:
                        shared_mode["branch"] = "b1"
                        pr = tr(latents, tv, neg_embeds, rt.pipe.freqs_cis, neg_mask, ref_image_hidden_states=[ref_latents])
                        shared_mode["branch"] = "b2"
                        pu = tr(latents, tv, neg_embeds, rt.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None)
                        pred = pu + rt.image_guidance_scale * (pr - pu) + rt.text_guidance_scale * (pt - pr)
                    else:
                        shared_mode["branch"] = "b2"
                        pu = tr(latents, tv, neg_embeds, rt.pipe.freqs_cis, neg_mask, ref_image_hidden_states=None)
                        pred = pu + rt.text_guidance_scale * (pt - pu)
                else:
                    pred = pt
                vel_cache = pred.detach()
                if shared_mode["action"] == "local":
                    local_steps_n += 1
                else:
                    full_steps_n += 1

            pre_lat = latents
            next_lat = rt.pipe.scheduler.step(pred, t, latents, return_dict=False)[0]
            if s_i == partition_step:
                t_f = float(ts_all[-1].item())
                est_x0 = pre_lat + (t_f - cur_t) * pred
                est_p = tr_mod.rearrange(est_x0.squeeze(0), "c (h p1) (w p2) -> 1 (h w) (p1 p2 c)", p1=p, p2=p)
                ed_ids, un_ids = multiref_region_partition(
                    est_p,
                    ref_patches,
                    grid_h=noisy_h,
                    grid_w=noisy_w,
                    ref_grids=ref_grids,
                    threshold=float(cfg_r.partition_threshold),
                    erosion_dilation=bool(cfg_r.erosion_dilation),
                )
                ed_1d = ed_ids.squeeze(0)
                shared_mode["ed_1d"] = ed_1d
                edited_ratio = float(max(1, ed_1d.numel()) / max(1, n_noisy))
                m_1d = torch.zeros(n_noisy, dtype=torch.bool, device=dev)
                m_1d[ed_1d] = True
                edited_mask_hw = m_1d.view(1, 1, noisy_h, noisy_w).repeat_interleave(p, dim=2).repeat_interleave(p, dim=3)
            if in_local_win and edited_mask_hw is not None:
                # Region preservation blend on unedited coordinates using cached velocity
                latents = torch.where(edited_mask_hw, next_lat, pre_lat + (float(ts_all[s_i + 1].item()) - cur_t) * vel_cache)
            else:
                latents = next_lat
            prev_t = cur_t
    finally:
        tr.forward = orig_fwd
        for blk, olf in zip(tr.layers, orig_layers):
            blk.forward = olf
        branch_kv_cache.clear()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    denoise_s = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    shift = float(getattr(rt.pipe.vae.config, "shift_factor", 0.0) or 0.0)
    scale = float(getattr(rt.pipe.vae.config, "scaling_factor", 1.0) or 1.0)
    dec = rt.pipe.vae.decode((latents / scale) + shift, return_dict=False)[0]
    arr = ((dec[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    out_img = Image.fromarray(arr).convert("RGB")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    vae_dec_s = time.perf_counter() - t_dec0
    tot_s = time.perf_counter() - req_t0

    eff_steps = full_steps_n + local_steps_n * edited_ratio
    eff_mac_spd = float(cfg_r.num_inference_steps / max(1e-6, eff_steps))
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return out_img, {
        "arm": "RegionE",
        "theoretical_macs_speedup": eff_mac_spd,
        "timings": {
            "vae_encode_s": vae_enc_s,
            "mllm_encode_s": mllm_pos_s + mllm_neg_s,
            "frontend_s": frontend_s,
            "denoise_s": denoise_s,
            "vae_decode_s": vae_dec_s,
            "total_request_s": tot_s,
        },
        "regione_stats": {
            "edited_ratio": round(edited_ratio, 4),
            "full_steps": int(full_steps_n),
            "local_compute_steps": int(local_steps_n),
            "avd_reuse_steps": int(avd_hits_n),
            "config": cfg_r.to_dict(),
        },
        "peak_vram_mib": peak_vram_mib,
    }


def _build_omnigen2_online_force_steps(
    cross_cfg: OnlineSelectorConfig,
    num_steps: int,
    *,
    include_anchor_and_cross_start: bool = True,
) -> frozenset[int]:
    n_steps = int(num_steps)
    pstep = int(cross_cfg.probe_step)
    force_steps: set[int] = {pstep}
    late25_s = (
        OMNIGEN2_LATE25_START_STEP
        if n_steps == OMNIGEN2_NUM_STEPS
        else max(1, (3 * n_steps) // 4)
    )
    cand_starts = [int(cross_cfg.reuse_start_cross), late25_s]
    t_starts = getattr(cross_cfg, "tiered_start_steps", None)
    if t_starts:
        cand_starts.extend(int(x) for x in t_starts)

    h_ages: list[int] = []
    base_h = max(0, int(getattr(cross_cfg, "handoff_age", 0) or 0))
    if base_h > 0:
        h_ages.append(base_h)
    h_tier = getattr(cross_cfg, "handoff_age_by_tier", None)
    if h_tier:
        h_ages.extend(int(x) for x in h_tier if x is not None and int(x) > 0)

    refresh_steps = {
        int(r)
        for r in (getattr(cross_cfg, "refresh_steps", ()) or ())
        if 0 <= int(r) < n_steps
    }
    force_steps.update(refresh_steps)

    if include_anchor_and_cross_start or getattr(cross_cfg, "mode", "cross") == "within":
        w_anc = int(getattr(cross_cfg, "within_anchor_step", pstep))
        if 0 <= w_anc < n_steps:
            force_steps.add(w_anc)
        if 0 <= w_anc + 1 < n_steps:
            force_steps.add(w_anc + 1)

    if include_anchor_and_cross_start:
        for st_s in cand_starts:
            anc_s = max(0, st_s - 1)
            if 0 <= anc_s < n_steps:
                force_steps.add(anc_s)
            if 0 <= st_s < n_steps:
                force_steps.add(st_s)

    if h_ages:
        for st_s in cand_starts:
            anc_s = max(0, st_s - 1)
            if anc_s >= pstep:
                if anc_s < n_steps:
                    force_steps.add(anc_s)
                if 0 <= st_s < n_steps:
                    force_steps.add(st_s)
                for h_k in h_ages:
                    handoff_s = anc_s + h_k + 1
                    if handoff_s < n_steps:
                        force_steps.add(handoff_s)
        for r_s in refresh_steps:
            if r_s + 1 < n_steps:
                force_steps.add(r_s + 1)
            for h_k in h_ages:
                handoff_s = r_s + h_k + 1
                if handoff_s < n_steps:
                    force_steps.add(handoff_s)

    return frozenset(s for s in force_steps if 0 <= s < n_steps)


def run_omnigen2_online_plus_cachedit(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cross_bank: PreRopeOmniGen2KVBank,
    sketch_banks: list[GpuSketchBank],
    cross_cfg: OnlineSelectorConfig,
    dbcache_cfg: DBCacheConfig,
    frontend_cache: OmniGen2ZeroDriftFrontendCache | None = None,
    use_c1_cache: bool = True,
    use_c2_vit_cache: bool = True,
    packed_int8: bool = True,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Orthogonal composition: Online-PerRef Pre-RoPE GQA SCA + Vanilla DBCache step skipping on OmniGen2."""
    from .v2_helpers import make_gpu_observer

    dev = rt.pipe.device
    sched = build_omnigen2_schedule("Native", len(images), steps=int(num_inference_steps))
    obs = make_gpu_observer(cross_cfg, sketch_banks, len(images), dev)

    tr = rt.model
    n_blocks = len(tr.layers)
    fn = max(1, min(int(dbcache_cfg.fn_blocks), max(1, n_blocks - 1)))
    bn = max(0, min(int(dbcache_cfg.bn_blocks), max(0, n_blocks - fn)))
    eff_cfg = DBCacheConfig(
        fn_blocks=fn,
        bn_blocks=bn,
        max_warmup_steps=int(dbcache_cfg.max_warmup_steps),
        max_continuous_cached_steps=int(dbcache_cfg.max_continuous_cached_steps),
        residual_diff_threshold=float(dbcache_cfg.residual_diff_threshold),
    )
    dc_stats = DBCacheStats(model="omnigen2", config=eff_cfg, total_blocks=n_blocks)
    force_steps = _build_omnigen2_online_force_steps(
        cross_cfg, int(num_inference_steps), include_anchor_and_cross_start=True
    )
    db_ctrl = {
        "cfg": eff_cfg,
        "stats": dc_stats,
        "force_steps": force_steps,
        "num_steps": int(num_inference_steps),
    }
    rt._dbcache_ctrl = db_ctrl  # type: ignore[attr-defined]
    try:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            num_inference_steps=int(num_inference_steps),
            supply_mode="async_h2d_int8",
            cross_bank=cross_bank,
            packed_int8=packed_int8,
            frontend_cache=frontend_cache,
            use_c1_cache=use_c1_cache,
            use_c2_vit_cache=use_c2_vit_cache,
            online_observer=obs,
            seed=seed,
        )
    finally:
        rt._dbcache_ctrl = None  # type: ignore[attr-defined]

    dc_sum = dc_stats.summary()
    on_mac = float(stats.get("theoretical_macs_speedup", 1.0))
    omitted_n2 = int(db_ctrl.get("omitted_n2_macs", 0) or 0)
    mac_nat = int(stats.get("theoretical_native_macs", 0) or 0)
    mac_meth_on = int(stats.get("theoretical_method_macs", 0) or 0)
    stats["online_only_macs_speedup"] = on_mac
    stats["cachedit_stats"] = dc_sum
    stats["omitted_n2_macs"] = omitted_n2
    if mac_nat > 0 and mac_meth_on > 0:
        eff_mac_meth = max(1, mac_meth_on - omitted_n2)
        stats["theoretical_method_macs"] = int(eff_mac_meth)
        stats["theoretical_macs_speedup"] = float(mac_nat) / float(eff_mac_meth)
    else:
        db_mac = float(dc_sum["effective_mac_speedup"])
        stats["theoretical_macs_speedup"] = float(on_mac * db_mac)
    return img, stats


def run_omnigen2_online_plus_teacache(
    rt: PerRefOmniGen2SCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cross_bank: PreRopeOmniGen2KVBank,
    sketch_banks: list[GpuSketchBank],
    cross_cfg: OnlineSelectorConfig,
    teacache_thresh: float = 0.2,
    teacache_coeffs: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, ...] | None = None,
    frontend_cache: OmniGen2ZeroDriftFrontendCache | None = None,
    use_c1_cache: bool = True,
    use_c2_vit_cache: bool = True,
    packed_int8: bool = True,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Orthogonal composition: Online-PerRef Pre-RoPE GQA SCA + TeaCache step skipping on OmniGen2."""
    from .v2_helpers import make_gpu_observer

    dev = rt.pipe.device
    sched = build_omnigen2_schedule("Native", len(images), steps=int(num_inference_steps))
    obs = make_gpu_observer(cross_cfg, sketch_banks, len(images), dev)

    eff_thresh = float(teacache_thresh if rel_l1_thresh is None else rel_l1_thresh)
    eff_coeffs = tuple(float(x) for x in (teacache_coeffs if coefficients is None else coefficients))
    tc_stats = TeaCacheStats(model="omnigen2", rel_l1_thresh=eff_thresh)
    force_steps = _build_omnigen2_online_force_steps(
        cross_cfg, int(num_inference_steps), include_anchor_and_cross_start=True
    )
    tc_ctrl = {
        "rel_l1_thresh": eff_thresh,
        "rescale_fn": np.poly1d(list(eff_coeffs)),
        "stats": tc_stats,
        "force_steps": force_steps,
        "num_steps": int(num_inference_steps),
    }
    rt._teacache_ctrl = tc_ctrl  # type: ignore[attr-defined]
    try:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            num_inference_steps=int(num_inference_steps),
            supply_mode="async_h2d_int8",
            cross_bank=cross_bank,
            packed_int8=packed_int8,
            frontend_cache=frontend_cache,
            use_c1_cache=use_c1_cache,
            use_c2_vit_cache=use_c2_vit_cache,
            online_observer=obs,
            seed=seed,
        )
    finally:
        rt._teacache_ctrl = None  # type: ignore[attr-defined]

    tc_sum = tc_stats.summary()
    on_mac = float(stats.get("theoretical_macs_speedup", 1.0))
    omitted_n2 = int(tc_ctrl.get("omitted_n2_macs", 0) or 0)
    mac_nat = int(stats.get("theoretical_native_macs", 0) or 0)
    mac_meth_on = int(stats.get("theoretical_method_macs", 0) or 0)
    stats["online_only_macs_speedup"] = on_mac
    stats["teacache_stats"] = tc_sum
    stats["omitted_n2_macs"] = omitted_n2
    if mac_nat > 0 and mac_meth_on > 0:
        eff_mac_meth = max(1, mac_meth_on - omitted_n2)
        stats["theoretical_method_macs"] = int(eff_mac_meth)
        stats["theoretical_macs_speedup"] = float(mac_nat) / float(eff_mac_meth)
    else:
        skip_r = float(tc_sum["skip_rate"])
        tc_mac = (1.0 / max(1e-6, 1.0 - skip_r)) if skip_r > 0.0 else 1.0
        stats["theoretical_macs_speedup"] = float(on_mac * tc_mac)
    return img, stats
