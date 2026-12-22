# SPDX-License-Identifier: Apache-2.0
"""Shared runtime adapters, warmup routines, masks, and calibration helpers for v2 shards (H0-H3)."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
import torch
from PIL import Image

from .common import clean_cuda
from .contract import SCARefPlan, compact_active_indices
from .flux2_runtime import (
    Flux2C1Cache,
    Flux2PreRopeStepBank,
    run_flux2_request,
)
from .fused_int8_rope import (
    PreRopeInt8KV,
    encode_pre_rope_grouped_int8,
    triton_available,
    triton_int8_dequant_rope_k_and_v_scatter,
)
from .metrics import rgb_sha256
from .online_selector import (
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineDecision,
    OnlineSelectorConfig,
)
from .omnigen2_runtime import (
    OMNIGEN2_LATE50_START_STEP,
    OMNIGEN2_NUM_STEPS,
    OMNIGEN2_PROBE_LAYERS,
    OMNIGEN2_PROBE_STEP,
    OMNIGEN2_WITHIN_ANCHOR_STEP,
    PerRefOmniGen2SCARuntime,
    PreRopeOmniGen2KVBank,
    build_omnigen2_schedule,
)
from .qwen_runtime import (
    BRANCHES,
    TOTAL_STEPS,
    ArmSchedule,
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    mutate_qwen_schedule_from_decision,
)
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_flux2_teacache, install_qwen_teacache

FLUX2_PROBE_LAYERS: tuple[int, ...] = (0, 4, 10, 17)
FLUX2_PROBE_STEP: int = 1
FLUX2_REUSE_STEPS: tuple[int, ...] = (2, 3)
FLUX2_SAFE_REUSE_STEPS: tuple[int, ...] = (3,)

QWEN_PROBE_LAYERS: tuple[int, ...] = (0, 15, 30, 45)
QWEN_PROBE_STEP: int = 4
QWEN_LATE50_CALLS: tuple[int, ...] = tuple(s * 2 + b for s in range(15, 28) for b in range(2))


def resize_case_images(case: dict[str, Any], resolution: int = 512) -> tuple[list[Image.Image], list[str], int, int]:
    """Return case images/hashes, scaling proportionally when ``resolution != 512``."""
    raw_imgs: list[Image.Image] = [r["image"] for r in case["images"]]
    if int(resolution) == 512:
        hashes = [str(r.get("rgb_sha") or rgb_sha256(im)) for r, im in zip(case["images"], raw_imgs)]
        return raw_imgs, hashes, 512, 512

    scale = float(resolution) / 512.0
    out_imgs: list[Image.Image] = []
    out_hashes: list[str] = []
    for im in raw_imgs:
        iw, ih = im.size
        nw = max(64, round(iw * scale / 32) * 32)
        nh = max(64, round(ih * scale / 32) * 32)
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGB")
        out_imgs.append(resized)
        out_hashes.append(rgb_sha256(resized))
    res_aligned = max(64, (int(resolution) // 32) * 32)
    return out_imgs, out_hashes, res_aligned, res_aligned


def warmup_triton_kernels(device: torch.device | str) -> dict[str, Any]:
    """Explicitly trigger JIT compilation & cache warmup of Triton INT8+RoPE kernels before timed trials."""
    dev = torch.device(device)
    if dev.type != "cuda" or not triton_available():
        return {"warmed": False, "reason": "no_cuda_or_triton"}
    for h_dim, g_sz, n_h in ((128, 32, 8), (120, 30, 7)):
        k_bf = torch.randn((1, 64, n_h, h_dim), dtype=torch.bfloat16, device=dev)
        v_bf = torch.randn((1, 64, n_h, h_dim), dtype=torch.bfloat16, device=dev)
        pkt = encode_pre_rope_grouped_int8(k_bf, v_bf, layout="qwen", group_size=g_sz, scale_dtype=torch.float16)
        cos = torch.ones((64, h_dim), dtype=torch.float32, device=dev)
        sin = torch.zeros((64, h_dim), dtype=torch.float32, device=dev)
        k_out = torch.empty((1, 64, n_h, h_dim), dtype=torch.bfloat16, device=dev)
        v_out = torch.empty((1, 64, n_h, h_dim), dtype=torch.bfloat16, device=dev)
        triton_int8_dequant_rope_k_and_v_scatter(
            pkt.k_int8,
            pkt.k_scale,
            pkt.v_int8,
            pkt.v_scale,
            cos,
            sin,
            k_out,
            v_out,
            layout="qwen",
            group_size=g_sz,
            dst_offset=0,
            rope_offset=0,
            use_triton=True,
        )
    torch.cuda.synchronize(dev)
    return {"warmed": True, "device": str(dev)}


def warmup_flux2_pipeline(pipe: Any, case: dict[str, Any], *, resolution: int = 512) -> None:
    """Warm up FLUX.2 CUDA graphs/allocators and Triton kernels before timed benchmarks."""
    imgs, hashes, h, w = resize_case_images(case, resolution=resolution)
    dev = pipe._execution_device
    warmup_triton_kernels(dev)
    run_flux2_request(
        pipe,
        images=imgs,
        image_hashes=hashes,
        prompt=str(case["p1_prompt"]),
        height=h,
        width=w,
        num_inference_steps=4,
        seed=0,
        uninstrumented=True,
    )
    clean_cuda(dev)


def warmup_qwen_runtime(
    rt: PerRefQwenSCARuntime,
    case: dict[str, Any],
    *,
    steps: int = TOTAL_STEPS,
    branches: int | None = None,
) -> None:
    """Warm up Qwen-Image-Edit CUDA allocators and Triton kernels before timed benchmarks."""
    imgs, hashes, _, _ = resize_case_images(case, resolution=rt.height)
    dev = rt.pipe._execution_device
    warmup_triton_kernels(dev)
    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    rt.generate(
        imgs,
        str(case["p1_prompt"]),
        image_hashes=hashes,
        schedule=build_qwen_schedule("Native", len(imgs), steps=int(steps), branches=eff_branches),
        seed=0,
        uninstrumented=True,
    )
    clean_cuda(dev)


def warmup_omnigen2_runtime(
    rt: PerRefOmniGen2SCARuntime,
    case: dict[str, Any],
    *,
    num_inference_steps: int = OMNIGEN2_NUM_STEPS,
) -> None:
    """Warm up OmniGen2 CUDA allocators and Triton kernels before timed benchmarks."""
    imgs, hashes, _, _ = resize_case_images(case, resolution=rt.height)
    dev = rt.pipe.device
    warmup_triton_kernels(dev)
    rt.generate(
        imgs,
        str(case["p1_prompt"]),
        image_hashes=hashes,
        schedule=build_omnigen2_schedule("Native", len(imgs), steps=int(num_inference_steps)),
        num_inference_steps=int(num_inference_steps),
        seed=0,
        uninstrumented=True,
    )
    clean_cuda(dev)


def build_selective_qwen_schedule(
    arm_name: str,
    n_refs: int,
    reuse_refs: tuple[int, ...] | list[int],
    *,
    mode: str = "cross",
    start_step: int = 15,
    anchor_step: int = 14,
) -> ArmSchedule:
    """Build deterministic Qwen schedule reusing ``reuse_refs`` from ``start_step..27``."""
    reuse_set = {int(k) for k in reuse_refs if 0 <= int(k) < n_refs}
    actions: list[list[list[str]]] = [
        [["fresh" for _ in range(n_refs)] for _ in range(BRANCHES)] for _ in range(TOTAL_STEPS)
    ]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(BRANCHES)] for _ in range(TOTAL_STEPS)
    ]
    for s in range(int(start_step), TOTAL_STEPS):
        for b in range(BRANCHES):
            for k in reuse_set:
                actions[s][b][k] = "within" if mode == "within" else "cross"
                origins[s][b][k] = int(anchor_step) if mode == "within" else s
    return ArmSchedule(
        name=arm_name,
        steps=TOTAL_STEPS,
        branches=BRANCHES,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),  # type: ignore[arg-type]
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="none" if mode == "within" else "same_asset",
    )


def build_selective_flux2_plans(
    hashes: list[str],
    reuse_refs: tuple[int, ...] | list[int],
    *,
    reuse_steps: tuple[int, ...] = FLUX2_REUSE_STEPS,
    mode: str = "cross",
    anchor_step: int | None = None,
    retire_steps_by_ref: dict[int, int] | None = None,
    token_masks: dict[int, torch.Tensor | None] | None = None,
) -> dict[int, SCARefPlan]:
    reuse_set = {int(k) for k in reuse_refs}
    plans: dict[int, SCARefPlan] = {}
    for k, sha in enumerate(hashes):
        plans[k] = SCARefPlan(
            ref_idx=k,
            ref_sha256=sha,
            reuse_steps=tuple(reuse_steps) if k in reuse_set else (),
            source_round=0 if (k in reuse_set and mode == "cross") else None,
            anchor_step=int(anchor_step) if (k in reuse_set and anchor_step is not None) else None,
            retire_step=None if retire_steps_by_ref is None else retire_steps_by_ref.get(k),
            token_mask=None if token_masks is None else token_masks.get(k),
        )
    return plans


def remap_kv_bank_refs(bank: PreRopeQwenKVBank | Flux2PreRopeStepBank | PreRopeOmniGen2KVBank, ref_map: dict[int, int]) -> Any:
    """Remap cached Pre-RoPE reference indices ``src_ref_k -> dst_ref_k`` while preserving source-set provenance."""
    if isinstance(bank, PreRopeOmniGen2KVBank):
        out_o = PreRopeOmniGen2KVBank(
            payload_dtype=bank.payload_dtype,
            group_size=bank.group_size,
            pin_memory=bank.pin_memory,
            packed_int8=bank.packed_int8,
            keep_on_device=bank.keep_on_device,
            group_sizes=None,
            n_layers=bank.n_layers,
            capture_calls=bank.capture_calls,
            source_ref_hashes=tuple(bank.source_ref_hashes),
            bank_version=bank.bank_version,
        )
        for (call_i, layer_i, src_k), val in bank.entries.items():
            if src_k in ref_map:
                dst_k = int(ref_map[src_k])
                out_o.entries[(call_i, layer_i, dst_k)] = val
                if src_k in bank.ref_sha_by_k:
                    out_o.ref_sha_by_k[dst_k] = bank.ref_sha_by_k[src_k]
        return out_o

    if isinstance(bank, PreRopeQwenKVBank):
        out = PreRopeQwenKVBank(
            payload_dtype=bank.payload_dtype,
            group_size=bank.group_size,
            pin_memory=bank.pin_memory,
            packed_int8=bank.packed_int8,
            keep_on_device=bank.keep_on_device,
            group_sizes=None,
            n_layers=bank.n_layers,
            sigmas=list(bank.sigmas),
            capture_calls=bank.capture_calls,
            source_ref_hashes=tuple(bank.source_ref_hashes),
            bank_version=bank.bank_version,
        )
        for (call_i, layer_i, src_k), val in bank.entries.items():
            if src_k in ref_map:
                dst_k = int(ref_map[src_k])
                out.entries[(call_i, layer_i, dst_k)] = val
                if src_k in bank.ref_sha_by_k:
                    out.ref_sha_by_k[dst_k] = bank.ref_sha_by_k[src_k]
        return out

    out_f = Flux2PreRopeStepBank(
        payload_dtype=bank.payload_dtype,
        group_size=bank.group_size,
        pin_memory=bank.pin_memory,
        packed_int8=bank.packed_int8,
        keep_on_device=bank.keep_on_device,
        capture_steps=bank.capture_steps,
        source_ref_hashes=tuple(bank.source_ref_hashes),
        bank_version=bank.bank_version,
    )
    for (step_i, layer_i, src_k), val in bank.entries.items():
        if src_k in ref_map:
            dst_k = int(ref_map[src_k])
            out_f.entries[(step_i, layer_i, dst_k)] = val
            if src_k in bank.ref_sha_by_k:
                out_f.ref_sha_by_k[dst_k] = bank.ref_sha_by_k[src_k]
            if src_k in bank.ref_tokens_by_k:
                out_f.ref_tokens_by_k[dst_k] = bank.ref_tokens_by_k[src_k]
    return out_f


def remap_sketch_bank_refs(sketch: GpuSketchBank, ref_map: dict[int, int]) -> GpuSketchBank:
    """Remap ``(layer_idx, ref_k)`` entries inside a ``GpuSketchBank`` for AddRef / DropRef ops."""
    out = GpuSketchBank(
        probe_step=sketch.probe_step,
        probe_layers=sketch.probe_layers,
        pool_stride=sketch.pool_stride,
        n_refs=(max(ref_map.values()) + 1 if ref_map else 0),
        source_ref_hashes=tuple(sketch.source_ref_hashes),
    )
    for (layer_i, src_k), ten in sketch.entries.items():
        if src_k in ref_map:
            dst_k = int(ref_map[src_k])
            out.entries[(layer_i, dst_k)] = ten
            if src_k in sketch.ref_sha_by_k:
                out.ref_sha_by_k[dst_k] = sketch.ref_sha_by_k[src_k]
    return out


def attn_token_masks_from_records(
    records: list[dict[str, Any]],
    ref_lengths: list[int],
    retention_ratio: float,
    *,
    block_align: int = 16,
) -> dict[int, torch.Tensor]:
    """Build per-reference block-aligned boolean retention masks from attention-mass probes."""
    agg: dict[int, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k, n in enumerate(ref_lengths)}
    for rec in records:
        per_tok = rec.get("token_scores") or rec.get("per_token_mass") or {}
        for rk, vec in per_tok.items():
            k_i = int(rk)
            if k_i in agg and len(vec) == ref_lengths[k_i]:
                agg[k_i] += np.asarray(vec, dtype=np.float64)

    masks: dict[int, torch.Tensor] = {}
    for k_i, scores in agg.items():
        n_tok = ref_lengths[k_i]
        keep_n = max(block_align, int(math.ceil(n_tok * float(retention_ratio))))
        keep_n = min(n_tok, keep_n)
        top_idx = np.argsort(-scores, kind="stable")[:keep_n]
        raw_mask = torch.zeros(n_tok, dtype=torch.bool)
        raw_mask[torch.as_tensor(top_idx, dtype=torch.long)] = True
        compacted = compact_active_indices(raw_mask, block_align=block_align)
        aligned_mask = torch.zeros(n_tok, dtype=torch.bool)
        aligned_mask[compacted.long()] = True
        masks[k_i] = aligned_mask
    return masks


def suggest_teacache_candidates(
    traces: list[list[float]],
    *,
    is_flux2: bool,
    is_few_step: bool = False,
) -> list[float]:
    """Pick dense distinct relative-L1 threshold candidates directly from Cal12 trace quantiles."""
    flat = sorted(float(x) for tr in traces for x in tr if x > 0.0)
    if not flat:
        if is_flux2:
            return [0.10, 0.16, 0.24, 0.34, 0.46, 0.60]
        if is_few_step:
            return [0.06, 0.10, 0.16, 0.22, 0.30, 0.40, 0.52]
        return [0.04, 0.07, 0.10, 0.15, 0.22, 0.32, 0.44, 0.58]
    q = lambda p: float(flat[min(len(flat) - 1, max(0, int(round(p * (len(flat) - 1)))))])
    if is_flux2:
        # 4-step FLUX.2: 6-point grid
        cands = [q(0.15) * 1.02, q(0.30) * 1.02, q(0.45) * 1.02, q(0.60) * 1.02, q(0.75) * 1.02, q(0.90) * 1.05]
    elif is_few_step:
        # 8-step few-step distilled Qwen: 7-point grid
        cands = [q(0.08) * 0.8, q(0.15) * 1.02, q(0.25) * 1.02, q(0.38) * 1.02, q(0.52) * 1.02, q(0.68) * 1.02, q(0.82) * 1.02]
    else:
        # 28-step Qwen: 8-point grid
        cands = [
            q(0.05) * 0.6,
            q(0.08) * 0.85,
            q(0.12) * 1.0,
            q(0.18) * 1.1,
            q(0.26) * 1.25,
            q(0.38) * 1.45,
            q(0.52) * 1.75,
            q(0.70) * 2.1,
        ]
    uniq: list[float] = []
    for c in cands:
        v = max(0.015, round(c, 4))
        if not uniq or v >= round(uniq[-1] + 0.004, 4):
            uniq.append(v)
        else:
            uniq.append(round(uniq[-1] + 0.004, 4))
    return uniq


def default_selector_config(model: str, *, mode: str = "cross") -> OnlineSelectorConfig:
    if model == "flux2":
        return OnlineSelectorConfig(
            model="flux2",
            mode=mode,  # type: ignore[arg-type]
            probe_step=FLUX2_PROBE_STEP,
            probe_layers=FLUX2_PROBE_LAYERS,
            pool_stride=4,
            tau_reuse=0.28,
            tau_fallback=0.55,
            min_reuse_count=1,
            always_keep_top1_fresh_if_hetero=1.20,
            qwen_fallback_mode="fresh",
            reuse_start_cross=2,
            within_anchor_step=1,
        )
    if model == "omnigen2":
        return OnlineSelectorConfig(
            model="omnigen2",
            mode=mode,  # type: ignore[arg-type]
            probe_step=OMNIGEN2_PROBE_STEP,
            probe_layers=OMNIGEN2_PROBE_LAYERS,
            pool_stride=4,
            tau_reuse=0.35,
            tau_fallback=0.65,
            min_reuse_count=1,
            always_keep_top1_fresh_if_hetero=1.20,
            qwen_fallback_mode="fresh" if mode == "within" else "late25",
            reuse_start_cross=OMNIGEN2_LATE50_START_STEP,
            within_anchor_step=OMNIGEN2_WITHIN_ANCHOR_STEP,
        )
    return OnlineSelectorConfig(
        model="qwen",
        mode=mode,  # type: ignore[arg-type]
        probe_step=QWEN_PROBE_STEP,
        probe_layers=QWEN_PROBE_LAYERS,
        pool_stride=4,
        tau_reuse=0.35,
        tau_fallback=0.65,
        min_reuse_count=1,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="fresh" if mode == "within" else "late25",
        reuse_start_cross=15,
        within_anchor_step=14,
    )


def selector_search_grid(model: str, *, mode: str = "cross") -> list[dict[str, Any]]:
    if model == "flux2":
        tau_reuses: tuple[float, ...] = (0.18, 0.25, 0.32, 0.42, 0.60)
        tau_fallbacks: tuple[float, ...] = (0.40, 0.55, 0.75, 1.20)
        heteros: tuple[float | None, ...] = (None, 1.15, 1.25)
    elif model == "omnigen2" and mode == "cross":
        tau_reuses = (0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.44, 0.52)
        tau_fallbacks = (0.36, 0.46, 0.58, 0.72)
        heteros = (1.05, 1.12, 1.20, 1.35, None)
    else:
        tau_reuses = (0.20, 0.28, 0.36, 0.48, 0.68)
        tau_fallbacks = (0.45, 0.60, 0.80, 1.20)
        heteros = (None, 1.15, 1.25)
    out: list[dict[str, Any]] = []
    for tr in tau_reuses:
        for tf in tau_fallbacks:
            if tf < tr:
                continue
            for hr in heteros:
                out.append({"tau_reuse": tr, "tau_fallback": tf, "always_keep_top1_fresh_if_hetero": hr})
    return out


def run_flux2_teacache(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    height: int,
    width: int,
    seed: int,
    rel_l1_thresh: float,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
) -> dict[str, Any]:
    with install_flux2_teacache(
        pipe.transformer, rel_l1_thresh=float(rel_l1_thresh), coefficients=coefficients, num_steps=4
    ) as tc_stats:
        res = run_flux2_request(
            pipe,
            images=images,
            image_hashes=image_hashes,
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=4,
            seed=seed,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    res["teacache_stats"] = tc_sum
    skip_r = float(tc_sum["skip_rate"])
    if skip_r > 0.0:
        res["theoretical_macs_speedup"] = 1.0 / max(1e-6, 1.0 - skip_r)
    return res


def run_qwen_teacache(
    rt: PerRefQwenSCARuntime,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    rel_l1_thresh: float,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    num_steps: int = TOTAL_STEPS,
    branches: int | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    sched = build_qwen_schedule("Native", len(images), steps=int(num_steps), branches=eff_branches)
    cfg_enabled = eff_branches > 1
    with install_qwen_teacache(
        rt.model,
        rel_l1_thresh=float(rel_l1_thresh),
        coefficients=coefficients,
        num_steps=int(num_steps),
        cfg=cfg_enabled,
    ) as tc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            seed=seed,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    stats["teacache_stats"] = tc_sum
    skip_r = float(tc_sum["skip_rate"])
    if skip_r > 0.0:
        stats["theoretical_macs_speedup"] = 1.0 / max(1e-6, 1.0 - skip_r)
    return img, stats


def make_gpu_observer(
    cfg: OnlineSelectorConfig,
    sketch_banks: list[GpuSketchBank],
    n_refs: int,
    device: torch.device | str,
) -> GpuOnlineDriftObserver:
    if not sketch_banks:
        sketch_banks = [GpuSketchBank(probe_step=0, probe_layers=cfg.probe_layers, pool_stride=cfg.pool_stride, n_refs=n_refs)]
    return GpuOnlineDriftObserver(cfg, n_refs=n_refs, sketch_banks=sketch_banks, device=device)
