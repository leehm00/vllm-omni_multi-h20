# SPDX-License-Identifier: Apache-2.0
"""Strictly naive, pure-PyTorch external baselines (Cache-DiT, ToCa, RegionE) for Qwen-2509 and FLUX.2-klein-4B.

All baselines in this module intentionally run on native ``diffusers`` operators WITHOUT any
of our system optimizations (no Triton fused kernels, no packed INT8 KV, no C1+C2 frontend cache,
and no cross-round Pre-RoPE KV sharing).
"""

from __future__ import annotations

import contextlib
import gc
import math
import time
import types
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .metrics import rgb_sha256
from .qwen_runtime import TOTAL_STEPS
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_qwen_teacache

# ---------------------------------------------------------------------------
# 1. Vanilla Cache-DiT (DBCache: Fn / Bn / Residual L1 Diff, NO TaylorSeer, NO SCM)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DBCacheConfig:
    fn_blocks: int = 1
    bn_blocks: int = 0
    max_warmup_steps: int = 4
    max_continuous_cached_steps: int = 3
    residual_diff_threshold: float = 0.12

    def to_dict(self) -> dict[str, Any]:
        return {
            "fn_blocks": int(self.fn_blocks),
            "bn_blocks": int(self.bn_blocks),
            "max_warmup_steps": int(self.max_warmup_steps),
            "max_continuous_cached_steps": int(self.max_continuous_cached_steps),
            "residual_diff_threshold": float(self.residual_diff_threshold),
        }


@dataclass
class DBCacheBranchState:
    cnt: int = 0
    continuous_cached: int = 0
    prev_fn_residual: torch.Tensor | None = None
    cached_mn_hs_res: torch.Tensor | None = None
    cached_mn_enc_res: torch.Tensor | None = None
    cached_mn_joint_res: torch.Tensor | None = None
    skipped_calls: int = 0
    total_calls: int = 0
    rel_l1_trace: list[float] = field(default_factory=list)
    last_active_sig: Any = None


@dataclass
class DBCacheStats:
    model: str
    config: DBCacheConfig
    total_blocks: int
    branches: dict[str, DBCacheBranchState] = field(default_factory=dict)

    @property
    def total_calls(self) -> int:
        return sum(b.total_calls for b in self.branches.values())

    @property
    def skipped_calls(self) -> int:
        return sum(b.skipped_calls for b in self.branches.values())

    @property
    def skip_rate(self) -> float:
        tot = self.total_calls
        return float(self.skipped_calls / tot) if tot else 0.0

    @property
    def effective_mac_speedup(self) -> float:
        tot_calls = self.total_calls
        if tot_calls <= 0 or self.total_blocks <= 0:
            return 1.0
        mn_blocks = max(0, self.total_blocks - self.config.fn_blocks - self.config.bn_blocks)
        frac_skipped = (self.skipped_calls * mn_blocks) / float(tot_calls * self.total_blocks)
        return float(1.0 / max(1e-6, 1.0 - frac_skipped))

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "config": self.config.to_dict(),
            "total_blocks": int(self.total_blocks),
            "total_calls": self.total_calls,
            "skipped_calls": self.skipped_calls,
            "skip_rate": self.skip_rate,
            "effective_mac_speedup": self.effective_mac_speedup,
            "rel_l1_traces": {k: list(v.rel_l1_trace) for k, v in self.branches.items()},
        }


def _should_compute_dbcache(
    state: DBCacheBranchState,
    fn_residual: torch.Tensor,
    *,
    cfg: DBCacheConfig,
    total_steps: int | None,
) -> bool:
    idx = state.cnt
    state.total_calls += 1
    if idx == 0 or idx < int(cfg.max_warmup_steps) or state.prev_fn_residual is None:
        state.continuous_cached = 0
        return True
    if total_steps is not None and idx >= total_steps - 1:
        state.continuous_cached = 0
        return True

    prev = state.prev_fn_residual
    if tuple(prev.shape) != tuple(fn_residual.shape):
        state.continuous_cached = 0
        return True

    denom = float(prev.abs().mean().clamp_min(1e-8).item())
    rel_l1 = float((fn_residual - prev).abs().mean().item()) / denom
    state.rel_l1_trace.append(rel_l1)

    if (
        cfg.residual_diff_threshold > 0.0
        and rel_l1 < float(cfg.residual_diff_threshold)
        and state.continuous_cached < int(cfg.max_continuous_cached_steps)
    ):
        state.skipped_calls += 1
        state.continuous_cached += 1
        return False

    state.continuous_cached = 0
    return True


def suggest_cachedit_candidates(traces: list[list[float]], *, is_flux2: bool) -> list[float]:
    """Select dense distinct DBCache residual_diff_threshold candidates purely from Cal12 traces."""
    flat = sorted(float(x) for tr in traces for x in tr if x > 0.0)
    if not flat:
        return [0.08, 0.14, 0.22, 0.30, 0.40, 0.52] if is_flux2 else [0.05, 0.08, 0.12, 0.18, 0.25, 0.34, 0.45]

    def _q(p: float) -> float:
        return float(flat[min(len(flat) - 1, max(0, int(round(p * (len(flat) - 1)))))])

    if is_flux2:
        raw = [_q(0.15) * 1.02, _q(0.30) * 1.02, _q(0.45) * 1.02, _q(0.62) * 1.02, _q(0.78) * 1.02, _q(0.90) * 1.05]
    else:
        raw = [
            _q(0.08) * 0.85,
            _q(0.15) * 0.95,
            _q(0.25) * 1.02,
            _q(0.38) * 1.02,
            _q(0.52) * 1.02,
            _q(0.68) * 1.02,
            _q(0.84) * 1.05,
        ]

    uniq: list[float] = []
    for c in raw:
        v = max(0.015, round(c, 4))
        if not uniq or v >= round(uniq[-1] + 0.004, 4):
            uniq.append(v)
        else:
            uniq.append(round(uniq[-1] + 0.004, 4))
    return uniq


def _compute_text_seq_len_from_mask_compat(
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
) -> tuple[int, Any, torch.Tensor | None]:
    try:
        from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask

        return compute_text_seq_len_from_mask(encoder_hidden_states, encoder_hidden_states_mask)
    except Exception:
        return int(encoder_hidden_states.shape[1]), None, encoder_hidden_states_mask


def _qwen_build_modulate_index(
    transformer: Any,
    img_shapes: list[Any] | None,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    zero_cond_t = bool(getattr(transformer, "zero_cond_t", False))
    ts = timestep
    if zero_cond_t and img_shapes is not None:
        ts = torch.cat([ts, ts * 0], dim=0)
        modulate_index = torch.tensor(
            [[0] * int(math.prod(sample[0])) + [1] * sum(int(math.prod(s)) for s in sample[1:]) for sample in img_shapes],
            device=ts.device,
            dtype=torch.int,
        )
        return ts, modulate_index
    return ts, None


@contextlib.contextmanager
def install_qwen_cachedit(
    transformer: Any,
    *,
    cfg_spec: DBCacheConfig,
    num_steps: int | None = 28,
    cfg: bool = True,
    force_compute_steps: frozenset[int] = frozenset(),
    force_compute_fn: Callable[[], bool] | None = None,
    active_sig_fn: Callable[[], Any] | None = None,
    noisy_token_count_fn: Callable[[], int | None] | None = None,
    on_skip_callback: Callable[[], None] | None = None,
):
    """Attach pure-PyTorch Vanilla Cache-DiT (DBCache, no TaylorSeer/SCM) to ``QwenImageTransformer2DModel.forward``."""
    orig_forward = transformer.forward
    n_blocks = len(transformer.transformer_blocks)
    fn = max(1, min(int(cfg_spec.fn_blocks), n_blocks - 1)) if n_blocks > 1 else 1
    bn = max(0, min(int(cfg_spec.bn_blocks), max(0, n_blocks - fn)))
    eff_cfg = DBCacheConfig(
        fn_blocks=fn,
        bn_blocks=bn,
        max_warmup_steps=int(cfg_spec.max_warmup_steps),
        max_continuous_cached_steps=int(cfg_spec.max_continuous_cached_steps),
        residual_diff_threshold=float(cfg_spec.residual_diff_threshold),
    )
    stats = DBCacheStats(model="qwen-2509", config=eff_cfg, total_blocks=n_blocks)
    call_counter = {"n": 0}

    def dbcache_forward(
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
        del txt_seq_lens
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        branch = f"b{call_counter['n'] % (2 if cfg else 1)}"
        call_counter["n"] += 1
        state = stats.branches.setdefault(branch, DBCacheBranchState())

        if active_sig_fn is not None:
            cur_sig = active_sig_fn()
            if state.last_active_sig is not None and cur_sig != state.last_active_sig:
                state.prev_fn_residual = None
                state.cached_mn_hs_res = None
                state.cached_mn_enc_res = None
                state.continuous_cached = 0
            state.last_active_sig = cur_sig

        hs = transformer.img_in(hidden_states)
        ts, modulate_index = _qwen_build_modulate_index(transformer, img_shapes, timestep.to(hs.dtype))
        enc = transformer.txt_in(transformer.txt_norm(encoder_hidden_states))
        text_seq_len, _, enc_mask = _compute_text_seq_len_from_mask_compat(enc, encoder_hidden_states_mask)
        g_in = guidance.to(hs.dtype) * 1000 if guidance is not None else None
        temb = (
            transformer.time_text_embed(ts, hs, additional_t_cond)
            if g_in is None
            else transformer.time_text_embed(ts, g_in, hs, additional_t_cond)
        )
        image_rotary_emb = transformer.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hs.device)
        block_attn_kwargs = attention_kwargs.copy() if attention_kwargs is not None else {}
        if enc_mask is not None:
            bs, img_seq_len = hs.shape[:2]
            img_mask = torch.ones((bs, img_seq_len), dtype=torch.bool, device=hs.device)
            block_attn_kwargs["attention_mask"] = torch.cat([enc_mask, img_mask], dim=1)

        def _run_blk(idx_b: int, cur_hs: torch.Tensor, cur_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            blk = transformer.transformer_blocks[idx_b]
            cur_enc, cur_hs = blk(
                hidden_states=cur_hs,
                encoder_hidden_states=cur_enc,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=block_attn_kwargs,
                modulate_index=modulate_index,
            )
            if controlnet_block_samples is not None:
                interval = int(math.ceil(n_blocks / len(controlnet_block_samples)))
                cur_hs = cur_hs + controlnet_block_samples[idx_b // interval]
            return cur_hs, cur_enc

        orig_hs = hs
        for idx_b in range(fn):
            hs, enc = _run_blk(idx_b, hs, enc)
        fn_res = hs - orig_hs
        n_noisy = noisy_token_count_fn() if noisy_token_count_fn is not None else None
        if n_noisy is None and img_shapes and len(img_shapes[0]) > 1:
            n_noisy = int(math.prod(img_shapes[0][0]))
        fn_res_cmp = fn_res[:, :n_noisy] if (n_noisy is not None and 0 < int(n_noisy) <= fn_res.shape[1]) else fn_res

        has_mn_cache = (
            state.cached_mn_hs_res is not None
            and state.cached_mn_enc_res is not None
            and tuple(state.cached_mn_hs_res.shape) == tuple(hs.shape)
            and tuple(state.cached_mn_enc_res.shape) == tuple(enc.shape)
        )
        if state.cnt in force_compute_steps or (force_compute_fn is not None and bool(force_compute_fn())):
            state.total_calls += 1
            state.continuous_cached = 0
            should_compute = True
        else:
            should_compute = _should_compute_dbcache(state, fn_res_cmp, cfg=eff_cfg, total_steps=num_steps)

        mid_end = n_blocks - bn
        if not should_compute and has_mn_cache:
            assert state.cached_mn_hs_res is not None and state.cached_mn_enc_res is not None
            hs = hs + state.cached_mn_hs_res
            enc = enc + state.cached_mn_enc_res
            if on_skip_callback is not None:
                on_skip_callback()
        else:
            hs_mid0, enc_mid0 = hs, enc
            for idx_b in range(fn, mid_end):
                hs, enc = _run_blk(idx_b, hs, enc)
            state.cached_mn_hs_res = (hs - hs_mid0).detach()
            state.cached_mn_enc_res = (enc - enc_mid0).detach()
            state.prev_fn_residual = fn_res_cmp.detach()

        for idx_b in range(mid_end, n_blocks):
            hs, enc = _run_blk(idx_b, hs, enc)

        state.cnt += 1
        zero_cond_t = bool(getattr(transformer, "zero_cond_t", False))
        temb_out = temb.chunk(2, dim=0)[0] if zero_cond_t else temb
        hs = transformer.norm_out(hs, temb_out)
        output = transformer.proj_out(hs)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    transformer.forward = dbcache_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_forward


@contextlib.contextmanager
def install_flux2_cachedit(
    transformer: Any,
    *,
    cfg_spec: DBCacheConfig,
    num_steps: int | None = 4,
):
    """Attach pure-PyTorch Vanilla Cache-DiT (DBCache, no TaylorSeer/SCM) to ``Flux2Transformer2DModel.forward``."""
    orig_forward = transformer.forward
    n_dual = len(transformer.transformer_blocks)
    n_single = len(transformer.single_transformer_blocks)
    total_blocks = n_dual + n_single
    fn = max(1, min(int(cfg_spec.fn_blocks), max(1, total_blocks - 1)))
    bn = max(0, min(int(cfg_spec.bn_blocks), max(0, total_blocks - fn)))
    eff_cfg = DBCacheConfig(
        fn_blocks=fn,
        bn_blocks=bn,
        max_warmup_steps=int(cfg_spec.max_warmup_steps),
        max_continuous_cached_steps=int(cfg_spec.max_continuous_cached_steps),
        residual_diff_threshold=float(cfg_spec.residual_diff_threshold),
    )
    stats = DBCacheStats(model="flux2-klein-4b", config=eff_cfg, total_blocks=total_blocks)

    def dbcache_forward(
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

        state = stats.branches.setdefault("default", DBCacheBranchState())
        num_txt_tokens = int(encoder_hidden_states.shape[1])

        ts = timestep.to(hidden_states.dtype) * 1000
        g_in = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
        temb = transformer.time_guidance_embed(ts, g_in)

        double_mod_img = transformer.double_stream_modulation_img(temb)
        double_mod_txt = transformer.double_stream_modulation_txt(temb)
        single_mod = transformer.single_stream_modulation(temb)

        hs = transformer.x_embedder(hidden_states)
        enc = transformer.context_embedder(encoder_hidden_states)

        i_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
        t_ids = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
        noisy_mask = (i_ids[:, 0] == 0) if i_ids is not None else None
        n_noisy_flux = int(noisy_mask.sum().item()) if noisy_mask is not None else 0
        img_rot = transformer.pos_embed(i_ids)
        txt_rot = transformer.pos_embed(t_ids)
        concat_rot = (
            torch.cat([txt_rot[0], img_rot[0]], dim=0),
            torch.cat([txt_rot[1], img_rot[1]], dim=0),
        )

        # Dual blocks + First Fn blocks check (Fn <= n_dual in standard DBCache on FLUX)
        fn_dual = min(fn, n_dual)
        orig_hs = hs
        for idx_b in range(fn_dual):
            enc, hs = transformer.transformer_blocks[idx_b](
                hidden_states=hs,
                encoder_hidden_states=enc,
                temb_mod_img=double_mod_img,
                temb_mod_txt=double_mod_txt,
                image_rotary_emb=concat_rot,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        if fn <= n_dual:
            fn_res = hs - orig_hs
            fn_res_cmp = (
                fn_res[:, noisy_mask] if (noisy_mask is not None and 0 < n_noisy_flux < fn_res.shape[1]) else fn_res
            )
            has_cache = (
                state.cached_mn_joint_res is not None
                and state.cached_mn_joint_res.ndim == 3
                and int(state.cached_mn_joint_res.shape[0]) == int(hs.shape[0])
                and int(state.cached_mn_joint_res.shape[1]) == (num_txt_tokens + int(hs.shape[1]))
                and int(state.cached_mn_joint_res.shape[2]) == int(hs.shape[2])
            )
            should_compute = _should_compute_dbcache(state, fn_res_cmp, cfg=eff_cfg, total_steps=num_steps)
            single_tail_start = max(0, n_single - bn)
            if not should_compute and has_cache:
                assert state.cached_mn_joint_res is not None
                joint = torch.cat([enc, hs], dim=1) + state.cached_mn_joint_res
            else:
                joint_mid0 = torch.cat([enc, hs], dim=1)
                for idx_b in range(fn_dual, n_dual):
                    enc, hs = transformer.transformer_blocks[idx_b](
                        hidden_states=hs,
                        encoder_hidden_states=enc,
                        temb_mod_img=double_mod_img,
                        temb_mod_txt=double_mod_txt,
                        image_rotary_emb=concat_rot,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                joint = torch.cat([enc, hs], dim=1)
                for idx_s in range(0, single_tail_start):
                    joint = transformer.single_transformer_blocks[idx_s](
                        hidden_states=joint,
                        encoder_hidden_states=None,
                        temb_mod=single_mod,
                        image_rotary_emb=concat_rot,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                state.cached_mn_joint_res = (joint - joint_mid0).detach()
                state.prev_fn_residual = fn_res_cmp.detach()

            for idx_s in range(single_tail_start, n_single):
                joint = transformer.single_transformer_blocks[idx_s](
                    hidden_states=joint,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rot,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
        else:
            # Handle edge case Fn > n_dual gracefully
            joint = torch.cat([enc, hs], dim=1)
            fn_single = min(fn - n_dual, max(1, n_single - 1))
            orig_joint_hs = joint[:, num_txt_tokens:]
            for idx_s in range(fn_single):
                joint = transformer.single_transformer_blocks[idx_s](
                    hidden_states=joint,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rot,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            fn_res = joint[:, num_txt_tokens:] - orig_joint_hs
            fn_res_cmp = (
                fn_res[:, noisy_mask] if (noisy_mask is not None and 0 < n_noisy_flux < fn_res.shape[1]) else fn_res
            )
            has_cache = state.cached_mn_joint_res is not None and tuple(state.cached_mn_joint_res.shape) == tuple(joint.shape)
            should_compute = _should_compute_dbcache(state, fn_res_cmp, cfg=eff_cfg, total_steps=num_steps)
            single_tail_start = max(fn_single, n_single - bn)
            if not should_compute and has_cache:
                assert state.cached_mn_joint_res is not None
                joint = joint + state.cached_mn_joint_res
            else:
                joint_mid0 = joint
                for idx_s in range(fn_single, single_tail_start):
                    joint = transformer.single_transformer_blocks[idx_s](
                        hidden_states=joint,
                        encoder_hidden_states=None,
                        temb_mod=single_mod,
                        image_rotary_emb=concat_rot,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                state.cached_mn_joint_res = (joint - joint_mid0).detach()
                state.prev_fn_residual = fn_res_cmp.detach()
            for idx_s in range(single_tail_start, n_single):
                joint = transformer.single_transformer_blocks[idx_s](
                    hidden_states=joint,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rot,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

        state.cnt += 1
        out_hs = transformer.norm_out(joint[:, num_txt_tokens:, ...], temb)
        output = transformer.proj_out(out_hs)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    transformer.forward = dbcache_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_forward


# ---------------------------------------------------------------------------
# 2. Vanilla ToCa (Pure PyTorch Token-wise Feature Cache, unified all_image scope)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToCaConfig:
    num_steps: int
    num_layers: int
    fresh_ratio: float = 0.20
    fresh_threshold: int = 4
    ratio_scheduler: str = "ToCa-ddim50"
    soft_fresh_weight: float = 0.25
    spatial_bonus_ratio: float = 0.6
    spatial_grid_size: int = 2
    token_scope: Literal["all_image"] = "all_image"
    warmup_steps: int | None = None

    def effective_warmup_steps(self) -> int:
        max_w = max(0, int(self.num_steps) - 1)
        if self.warmup_steps is not None:
            return max(0, min(int(self.warmup_steps), max_w))
        default_w = 1 if self.num_steps <= 4 else (2 if self.num_steps <= 10 else 4)
        return max(0, min(default_w, max_w))

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_steps": int(self.num_steps),
            "num_layers": int(self.num_layers),
            "fresh_ratio": float(self.fresh_ratio),
            "fresh_threshold": int(self.fresh_threshold),
            "ratio_scheduler": str(self.ratio_scheduler),
            "soft_fresh_weight": float(self.soft_fresh_weight),
            "spatial_bonus_ratio": float(self.spatial_bonus_ratio),
            "spatial_grid_size": int(self.spatial_grid_size),
            "token_scope": self.token_scope,
            "warmup_steps": self.effective_warmup_steps(),
        }


def _toca_effective_ratio(cfg: ToCaConfig, *, step: int, layer: int, module: Literal["attn", "mlp"] = "mlp") -> float:
    base = float(cfg.fresh_ratio)
    num_steps = max(1, int(cfg.num_steps))
    layer_den = max(1, int(cfg.num_layers) - 1)
    sched = str(cfg.ratio_scheduler)
    if sched == "constant":
        ratio = base
    elif sched == "linear":
        w = 0.9
        ratio = base * (1.0 + w - 2.0 * w * step / num_steps)
    elif sched == "ToCa-ddim50":
        progress = step / max(1, num_steps - 1)
        step_factor = max(0.25, 1.5 - 1.0 * progress)
        layer_factor = 0.8 + 0.4 * layer / layer_den
        module_factor = 0.6 if module == "attn" else 1.0
        ratio = base * layer_factor * step_factor * module_factor
    else:
        ratio = base
    floor = 0.05 if base > 0.0 else 0.0
    return float(max(floor, min(1.0, ratio)))


def _apply_local_bonus_2d(
    score: torch.Tensor,
    *,
    bonus_ratio: float,
    grid_size: int = 2,
    grid_shapes: list[tuple[int, int]] | None = None,
) -> torch.Tensor:
    if bonus_ratio <= 0.0 or grid_size <= 0:
        return score
    bs, total_tok = score.shape
    if grid_shapes is None:
        side = int(math.isqrt(total_tok))
        if side * side != total_tok:
            return score
        grid_shapes = [(side, side)]
    if sum(gh * gw for gh, gw in grid_shapes) != total_tok:
        return score

    out_chunks: list[torch.Tensor] = []
    pos = 0
    for gh, gw in grid_shapes:
        ntok = gh * gw
        chunk = score[:, pos : pos + ntok]
        pos += ntok
        if gh % grid_size != 0 or gw % grid_size != 0:
            out_chunks.append(chunk)
            continue
        b_sz = grid_size * grid_size
        view = chunk.view(bs, gh // grid_size, grid_size, gw // grid_size, grid_size)
        view = view.permute(0, 1, 3, 2, 4).contiguous().view(bs, -1, b_sz)
        mx, mx_idx = view.max(dim=-1, keepdim=True)
        mask = torch.zeros_like(view)
        mask.scatter_(-1, mx_idx, 1.0)
        boosted = (view + mask * mx * float(bonus_ratio)).view(
            bs, gh // grid_size, gw // grid_size, grid_size, grid_size
        )
        out_chunks.append(boosted.permute(0, 1, 3, 2, 4).contiguous().view(bs, ntok))
    return torch.cat(out_chunks, dim=1)


@dataclass
class ToCaBranchState:
    cache_freq: dict[int, torch.Tensor] = field(default_factory=dict)
    img_attn_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    txt_attn_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    single_attn_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    single_proj_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    prev_tokens_cache: dict[int, torch.Tensor] = field(default_factory=dict)

    def reset_freq(self, layer_idx: int, bs: int, n_tok: int, device: torch.device) -> None:
        self.cache_freq[layer_idx] = torch.zeros((bs, n_tok), dtype=torch.int64, device=device)

    def update_prev_tokens(self, layer_idx: int, tokens: torch.Tensor) -> None:
        self.prev_tokens_cache[layer_idx] = tokens.detach()

    def select_fresh(
        self,
        tokens: torch.Tensor,
        *,
        cfg: ToCaConfig,
        step: int,
        layer_idx: int,
        grid_shapes: list[tuple[int, int]] | None,
    ) -> tuple[torch.Tensor, float]:
        bs, n_tok, _ = tokens.shape
        if layer_idx not in self.cache_freq or tuple(self.cache_freq[layer_idx].shape) != (bs, n_tok):
            self.reset_freq(layer_idx, bs, n_tok, tokens.device)
        cf = self.cache_freq[layer_idx]
        zero_thr = cf.max().to(torch.float32) + 1.0
        st_score = 1.0 - (cf.to(torch.float32) / zero_thr)

        prev = self.prev_tokens_cache.get(layer_idx)
        has_prev = prev is not None and tuple(prev.shape) == tuple(tokens.shape)
        if has_prev:
            assert prev is not None
            if prev.device != tokens.device:
                prev = prev.to(tokens.device)
            raw = (tokens.float() - prev.float()).norm(dim=-1) / prev.float().norm(dim=-1).clamp_min(1e-6)
        else:
            raw = tokens.float().norm(dim=-1)
        r_min = raw.min(dim=-1, keepdim=True).values
        r_max = raw.max(dim=-1, keepdim=True).values
        span = r_max - r_min
        normed = (raw - r_min) / span.clamp_min(1e-8)
        soft_score = torch.where(span >= 1e-8, normed, torch.full_like(normed, 0.5))

        score = st_score + float(cfg.soft_fresh_weight) * soft_score
        score = _apply_local_bonus_2d(
            score,
            bonus_ratio=float(cfg.spatial_bonus_ratio),
            grid_size=int(cfg.spatial_grid_size),
            grid_shapes=grid_shapes,
        )
        eff_ratio = _toca_effective_ratio(cfg, step=step, layer=layer_idx, module="mlp")
        k_fresh = max(0, min(n_tok, int(round(eff_ratio * n_tok))))
        if k_fresh == 0:
            fresh_idx = torch.empty((bs, 0), dtype=torch.long, device=tokens.device)
        elif k_fresh >= n_tok:
            fresh_idx = torch.arange(n_tok, dtype=torch.long, device=tokens.device).unsqueeze(0).expand(bs, -1)
        else:
            fresh_idx = score.argsort(dim=-1, descending=True)[:, :k_fresh]
        cf.add_(1)
        if k_fresh > 0:
            cf.scatter_(1, fresh_idx, 0)
        if has_prev:
            assert prev is not None
            if k_fresh >= n_tok:
                self.prev_tokens_cache[layer_idx] = tokens.detach().clone()
            elif k_fresh > 0:
                updated_prev = prev.clone()
                gidx_prev = fresh_idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
                fresh_tok = torch.gather(tokens.detach().to(dtype=updated_prev.dtype), dim=1, index=gidx_prev)
                updated_prev.scatter_(dim=1, index=gidx_prev, src=fresh_tok)
                self.prev_tokens_cache[layer_idx] = updated_prev
        else:
            self.prev_tokens_cache[layer_idx] = tokens.detach().clone()
        return fresh_idx, float(k_fresh / max(1, n_tok))


@dataclass
class ToCaStats:
    model: str
    config: ToCaConfig
    full_steps: int = 0
    toca_steps: int = 0
    fresh_ratios_realized: list[float] = field(default_factory=list)
    ffn_flop_fracs: list[float] = field(default_factory=list)
    branches: dict[str, ToCaBranchState] = field(default_factory=dict)

    def record_block_dims(self, seq_len: int, hidden_dim: int, ffn_mult: float = 4.0) -> None:
        attn_flops = 4.0 * hidden_dim * hidden_dim + 2.0 * seq_len * hidden_dim
        ffn_flops = 2.0 * ffn_mult * hidden_dim * hidden_dim
        ffn_frac = ffn_flops / max(1.0, attn_flops + ffn_flops)
        self.ffn_flop_fracs.append(float(ffn_frac))

    @property
    def mean_fresh_ratio(self) -> float:
        return float(sum(self.fresh_ratios_realized) / len(self.fresh_ratios_realized)) if self.fresh_ratios_realized else 1.0

    @property
    def effective_mac_speedup(self) -> float:
        tot = self.full_steps + self.toca_steps
        if tot <= 0:
            return 1.0
        # On ToCa steps: self-attention is skipped, FFN runs at realized fresh_ratio.
        ffn_frac = float(sum(self.ffn_flop_fracs) / len(self.ffn_flop_fracs)) if self.ffn_flop_fracs else 0.55
        toca_frac = ffn_frac * self.mean_fresh_ratio
        rel_cost = (self.full_steps + self.toca_steps * toca_frac) / float(tot)
        return float(1.0 / max(1e-6, rel_cost))

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "config": self.config.to_dict(),
            "full_steps": int(self.full_steps),
            "toca_steps": int(self.toca_steps),
            "mean_fresh_ratio": round(self.mean_fresh_ratio, 4),
            "effective_mac_speedup": round(self.effective_mac_speedup, 4),
        }


def _extract_qwen_gate(mod_params: torch.Tensor, index: torch.Tensor | None) -> torch.Tensor:
    _, _, gate = mod_params.chunk(3, dim=-1)
    if index is None:
        return gate.unsqueeze(1)
    actual_b = gate.size(0) // 2
    g0, g1 = gate[:actual_b].unsqueeze(1), gate[actual_b:].unsqueeze(1)
    return torch.where(index.unsqueeze(-1) == 0, g0, g1)


@contextlib.contextmanager
def install_qwen_toca(
    transformer: Any,
    *,
    cfg_spec: ToCaConfig,
    cfg: bool = True,
):
    """Attach pure-PyTorch ToCa (all_image unified scope) to QwenImageTransformer2DModel & blocks."""
    orig_model_fwd = transformer.forward
    saved_blocks = [(blk, blk.forward) for blk in transformer.transformer_blocks]
    stats = ToCaStats(model="qwen-2509", config=cfg_spec)
    w_steps = cfg_spec.effective_warmup_steps()
    state_ctx: dict[str, Any] = {"n": 0, "branch": "b0", "step": 0, "grid_shapes": None}

    def pre_step_fwd(*args: Any, **kwargs: Any):
        call_n = state_ctx["n"]
        n_br = 2 if cfg else 1
        state_ctx["branch"] = f"b{call_n % n_br}"
        state_ctx["step"] = call_n // n_br
        state_ctx["n"] += 1
        img_shapes = kwargs.get("img_shapes")
        if img_shapes:
            state_ctx["grid_shapes"] = [(int(s[1]), int(s[2])) for s in img_shapes[0]]
        else:
            state_ctx["grid_shapes"] = None
        if call_n % n_br == 0:
            step_i = state_ctx["step"]
            anchor_step = max(0, w_steps - 1)
            is_full = (
                (step_i < w_steps)
                or (step_i >= cfg_spec.num_steps - 1)
                or ((step_i - anchor_step) % max(1, cfg_spec.fresh_threshold) == 0)
            )
            if is_full:
                stats.full_steps += 1
            else:
                stats.toca_steps += 1
        return orig_model_fwd(*args, **kwargs)

    def make_block_fwd(layer_idx: int, orig_blk_fwd: Any):
        def block_fwd(
            module: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_mask: torch.Tensor,
            temb: torch.Tensor,
            image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
            modulate_index: torch.Tensor | None = None,
        ):
            step = int(state_ctx["step"])
            if layer_idx == 0 and step == 0 and state_ctx["branch"] == "b0":
                stats.record_block_dims(
                    int(hidden_states.shape[1]) + int(encoder_hidden_states.shape[1]),
                    int(hidden_states.shape[2]),
                )
            bstate = stats.branches.setdefault(str(state_ctx["branch"]), ToCaBranchState())
            has_cache = (
                layer_idx in bstate.img_attn_cache
                and layer_idx in bstate.mlp_cache
                and tuple(bstate.img_attn_cache[layer_idx].shape) == tuple(hidden_states.shape)
            )
            anchor_step = max(0, w_steps - 1)
            is_full = (
                (step < w_steps)
                or (step >= cfg_spec.num_steps - 1)
                or ((step - anchor_step) % max(1, cfg_spec.fresh_threshold) == 0)
                or not has_cache
            )

            img_mod1, img_mod2 = module.img_mod(temb).chunk(2, dim=-1)
            temb_txt = temb.chunk(2, dim=0)[0] if getattr(module, "zero_cond_t", False) else temb
            txt_mod1, txt_mod2 = module.txt_mod(temb_txt).chunk(2, dim=-1)

            if is_full:
                img_mod_in, img_gate1 = module._modulate(module.img_norm1(hidden_states), img_mod1, modulate_index)
                txt_mod_in, txt_gate1 = module._modulate(module.txt_norm1(encoder_hidden_states), txt_mod1)
                akw = joint_attention_kwargs or {}
                img_attn_out, txt_attn_out = module.attn(
                    hidden_states=img_mod_in,
                    encoder_hidden_states=txt_mod_in,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    image_rotary_emb=image_rotary_emb,
                    **akw,
                )
                hidden_states = hidden_states + img_gate1 * img_attn_out
                encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_out
                bstate.update_prev_tokens(layer_idx, hidden_states)

                img_mod2_in, img_gate2 = module._modulate(module.img_norm2(hidden_states), img_mod2, modulate_index)
                img_mlp_out = module.img_mlp(img_mod2_in)
                hidden_states = hidden_states + img_gate2 * img_mlp_out

                bstate.img_attn_cache[layer_idx] = img_attn_out.detach()
                bstate.txt_attn_cache[layer_idx] = txt_attn_out.detach()
                bstate.mlp_cache[layer_idx] = img_mlp_out.detach()
                bstate.reset_freq(layer_idx, hidden_states.shape[0], hidden_states.shape[1], hidden_states.device)
            else:
                img_gate1 = _extract_qwen_gate(img_mod1, modulate_index)
                txt_gate1 = _extract_qwen_gate(txt_mod1, None)
                hidden_states = hidden_states + img_gate1 * bstate.img_attn_cache[layer_idx]
                txt_cached = bstate.txt_attn_cache.get(layer_idx)
                if txt_cached is None or tuple(txt_cached.shape) != tuple(encoder_hidden_states.shape):
                    txt_cached = torch.zeros_like(encoder_hidden_states)
                encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_cached

                fresh_idx, real_r = bstate.select_fresh(
                    hidden_states,
                    cfg=cfg_spec,
                    step=step,
                    layer_idx=layer_idx,
                    grid_shapes=state_ctx["grid_shapes"],
                )
                if state_ctx["branch"] == "b0":
                    stats.fresh_ratios_realized.append(real_r)
                k_fresh = int(fresh_idx.shape[1])
                if k_fresh > 0:
                    gather_idx = fresh_idx.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1])
                    fresh_hs = torch.gather(hidden_states, dim=1, index=gather_idx)
                    sub_mod_idx = torch.gather(modulate_index, dim=1, index=fresh_idx) if modulate_index is not None else None
                    fresh_norm2 = module.img_norm2(fresh_hs)
                    fresh_mod2, _ = module._modulate(fresh_norm2, img_mod2, sub_mod_idx)
                    fresh_mlp = module.img_mlp(fresh_mod2)
                    img_mlp_out = bstate.mlp_cache[layer_idx].clone()
                    img_mlp_out.scatter_(dim=1, index=gather_idx, src=fresh_mlp)
                    bstate.mlp_cache[layer_idx] = img_mlp_out.detach()
                else:
                    img_mlp_out = bstate.mlp_cache[layer_idx]

                img_gate2 = _extract_qwen_gate(img_mod2, modulate_index)
                hidden_states = hidden_states + img_gate2 * img_mlp_out

            txt_mod2_in, txt_gate2 = module._modulate(module.txt_norm2(encoder_hidden_states), txt_mod2)
            encoder_hidden_states = encoder_hidden_states + txt_gate2 * module.txt_mlp(txt_mod2_in)

            if encoder_hidden_states.dtype == torch.float16:
                encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)
            return encoder_hidden_states, hidden_states

        return block_fwd

    for idx_b, (blk, orig_fn) in enumerate(saved_blocks):
        blk.forward = types.MethodType(make_block_fwd(idx_b, orig_fn), blk)
    transformer.forward = pre_step_fwd
    try:
        yield stats
    finally:
        transformer.forward = orig_model_fwd
        for blk, orig_fn in saved_blocks:
            blk.forward = orig_fn


@contextlib.contextmanager
def install_flux2_toca(
    transformer: Any,
    *,
    cfg_spec: ToCaConfig,
):
    """Attach pure-PyTorch ToCa (all_image unified scope) to Flux2Transformer2DModel dual & single blocks."""
    orig_model_fwd = transformer.forward
    n_dual = len(transformer.transformer_blocks)
    saved_dual = [(blk, blk.forward) for blk in transformer.transformer_blocks]
    saved_single = [(sblk, sblk.forward) for sblk in transformer.single_transformer_blocks]
    stats = ToCaStats(model="flux2-klein-4b", config=cfg_spec)
    w_steps = cfg_spec.effective_warmup_steps()
    state_ctx: dict[str, Any] = {"step": -1, "num_txt": 0, "grid_shapes": None}

    def model_wrapper(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ):
        state_ctx["step"] += 1
        state_ctx["num_txt"] = int(encoder_hidden_states.shape[1])
        # Derive per-patch-grid sizes from img_ids[:, 0] grouping if rectangular
        grid_shapes = None
        if img_ids is not None:
            ids_2d = img_ids[0] if img_ids.ndim == 3 else img_ids
            try:
                t_vals = ids_2d[:, 0].tolist()
                shapes: list[tuple[int, int]] = []
                cur = 0
                while cur < len(t_vals):
                    t0 = t_vals[cur]
                    nxt = cur + 1
                    while nxt < len(t_vals) and t_vals[nxt] == t0:
                        nxt += 1
                    sub = ids_2d[cur:nxt]
                    gh = int(torch.unique(sub[:, 1]).numel())
                    gw = int(torch.unique(sub[:, 2]).numel())
                    if gh * gw == (nxt - cur):
                        shapes.append((gh, gw))
                    else:
                        shapes = None
                        break
                    cur = nxt
                grid_shapes = shapes
            except Exception:
                grid_shapes = None
        state_ctx["grid_shapes"] = grid_shapes

        step = int(state_ctx["step"])
        anchor_step = max(0, w_steps - 1)
        is_full = (
            (step < w_steps)
            or (step >= cfg_spec.num_steps - 1)
            or ((step - anchor_step) % max(1, cfg_spec.fresh_threshold) == 0)
        )
        if is_full:
            stats.full_steps += 1
        else:
            stats.toca_steps += 1

        return orig_model_fwd(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=return_dict,
        )

    def make_dual_fwd(layer_idx: int):
        from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

        def dual_fwd(
            module: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb_mod_img: torch.Tensor,
            temb_mod_txt: torch.Tensor,
            image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
        ):
            step = int(state_ctx["step"])
            if layer_idx == 0 and step == 0:
                stats.record_block_dims(
                    int(hidden_states.shape[1]) + int(encoder_hidden_states.shape[1]),
                    int(hidden_states.shape[2]),
                )
            bstate = stats.branches.setdefault("default", ToCaBranchState())
            has_cache = (
                layer_idx in bstate.img_attn_cache
                and layer_idx in bstate.mlp_cache
                and tuple(bstate.img_attn_cache[layer_idx].shape) == tuple(hidden_states.shape)
            )
            anchor_step = max(0, w_steps - 1)
            is_full = (
                (step < w_steps)
                or (step >= cfg_spec.num_steps - 1)
                or ((step - anchor_step) % max(1, cfg_spec.fresh_threshold) == 0)
                or not has_cache
            )
            (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(temb_mod_img, 2)
            (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
                temb_mod_txt, 2
            )

            if is_full:
                norm_hs = (1.0 + scale_msa) * module.norm1(hidden_states) + shift_msa
                norm_enc = (1.0 + c_scale_msa) * module.norm1_context(encoder_hidden_states) + c_shift_msa
                akw = joint_attention_kwargs or {}
                attn_out, ctx_attn_out = module.attn(
                    hidden_states=norm_hs,
                    encoder_hidden_states=norm_enc,
                    image_rotary_emb=image_rotary_emb,
                    **akw,
                )
                hidden_states = hidden_states + gate_msa * attn_out
                bstate.update_prev_tokens(layer_idx, hidden_states)
                norm_hs2 = module.norm2(hidden_states) * (1.0 + scale_mlp) + shift_mlp
                ff_out = module.ff(norm_hs2)
                hidden_states = hidden_states + gate_mlp * ff_out
                bstate.img_attn_cache[layer_idx] = attn_out.detach()
                bstate.txt_attn_cache[layer_idx] = ctx_attn_out.detach()
                bstate.mlp_cache[layer_idx] = ff_out.detach()
                bstate.reset_freq(layer_idx, hidden_states.shape[0], hidden_states.shape[1], hidden_states.device)
            else:
                hidden_states = hidden_states + gate_msa * bstate.img_attn_cache[layer_idx]
                ctx_attn_out = bstate.txt_attn_cache[layer_idx]
                norm_hs2 = module.norm2(hidden_states) * (1.0 + scale_mlp) + shift_mlp
                fresh_idx, real_r = bstate.select_fresh(
                    hidden_states,
                    cfg=cfg_spec,
                    step=step,
                    layer_idx=layer_idx,
                    grid_shapes=state_ctx["grid_shapes"],
                )
                stats.fresh_ratios_realized.append(real_r)
                k_fresh = int(fresh_idx.shape[1])
                if k_fresh > 0:
                    gidx = fresh_idx.unsqueeze(-1).expand(-1, -1, norm_hs2.shape[-1])
                    fresh_in = torch.gather(norm_hs2, dim=1, index=gidx)
                    fresh_ff = module.ff(fresh_in)
                    ff_out = bstate.mlp_cache[layer_idx].clone()
                    ff_out.scatter_(dim=1, index=gidx, src=fresh_ff)
                    bstate.mlp_cache[layer_idx] = ff_out.detach()
                else:
                    ff_out = bstate.mlp_cache[layer_idx]
                hidden_states = hidden_states + gate_mlp * ff_out

            encoder_hidden_states = encoder_hidden_states + c_gate_msa * ctx_attn_out
            norm_enc2 = module.norm2_context(encoder_hidden_states) * (1.0 + c_scale_mlp) + c_shift_mlp
            encoder_hidden_states = encoder_hidden_states + c_gate_mlp * module.ff_context(norm_enc2)
            if encoder_hidden_states.dtype == torch.float16:
                encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
            return encoder_hidden_states, hidden_states

        return dual_fwd

    def make_single_fwd(single_idx: int):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, apply_rotary_emb

        g_layer = n_dual + single_idx

        def single_fwd(
            module: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None,
            temb_mod: torch.Tensor,
            image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
            split_hidden_states: bool = False,
            text_seq_len: int | None = None,
        ):
            if encoder_hidden_states is not None:
                text_seq_len = int(encoder_hidden_states.shape[1])
                hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            n_txt = int(text_seq_len) if text_seq_len is not None else int(state_ctx["num_txt"])
            step = int(state_ctx["step"])
            bstate = stats.branches.setdefault("default", ToCaBranchState())
            has_cache = (
                g_layer in bstate.single_attn_cache
                and g_layer in bstate.single_proj_cache
                and tuple(bstate.single_proj_cache[g_layer].shape) == tuple(hidden_states.shape)
            )
            anchor_step = max(0, w_steps - 1)
            is_full = (
                (step < w_steps)
                or (step >= cfg_spec.num_steps - 1)
                or ((step - anchor_step) % max(1, cfg_spec.fresh_threshold) == 0)
                or not has_cache
            )
            mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
            norm_hs = (1.0 + mod_scale) * module.norm(hidden_states) + mod_shift
            attn = module.attn

            if is_full:
                bstate.update_prev_tokens(g_layer, hidden_states[:, n_txt:])
                if idx_s == 0 and step == 0:
                    s_hd = int(hidden_states.shape[2])
                    s_ffn_h = int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)
                    stats.record_block_dims(int(hidden_states.shape[1]), s_hd, ffn_mult=float(s_ffn_h) / max(1.0, float(s_hd)))
                qkv_mlp = attn.to_qkv_mlp_proj(norm_hs)
                qkv_dim = 3 * int(attn.inner_dim)
                qkv, mlp_hidden = torch.split(
                    qkv_mlp, [qkv_dim, int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
                )
                query, key, value = qkv.chunk(3, dim=-1)
                query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
                key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
                value = value.unflatten(-1, (attn.heads, -1))
                if image_rotary_emb is not None:
                    query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                    key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
                proc = getattr(attn, "processor", None)
                attn_out = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=(joint_attention_kwargs or {}).get("attention_mask"),
                    backend=getattr(proc, "_attention_backend", None),
                    parallel_config=getattr(proc, "_parallel_config", None),
                )
                attn_out = attn_out.flatten(2, 3).to(query.dtype)
                mlp_act = attn.mlp_act_fn(mlp_hidden)
                proj_out = attn.to_out(torch.cat([attn_out, mlp_act], dim=-1))
                bstate.single_attn_cache[g_layer] = attn_out.detach()
                bstate.single_proj_cache[g_layer] = proj_out.detach()
                n_img = max(0, hidden_states.shape[1] - n_txt)
                bstate.reset_freq(g_layer, hidden_states.shape[0], n_img, hidden_states.device)
            else:
                img_slice = hidden_states[:, n_txt:]
                fresh_idx, real_r = bstate.select_fresh(
                    img_slice,
                    cfg=cfg_spec,
                    step=step,
                    layer_idx=g_layer,
                    grid_shapes=state_ctx["grid_shapes"],
                )
                stats.fresh_ratios_realized.append(real_r)
                bs = hidden_states.shape[0]
                txt_idx = torch.arange(n_txt, dtype=torch.long, device=hidden_states.device).unsqueeze(0).expand(bs, -1)
                recomp_idx = torch.cat([txt_idx, n_txt + fresh_idx], dim=1)
                gidx_norm = recomp_idx.unsqueeze(-1).expand(-1, -1, norm_hs.shape[-1])
                recomp_norm = torch.gather(norm_hs, dim=1, index=gidx_norm)

                qkv_dim = 3 * int(attn.inner_dim)
                mlp_w = attn.to_qkv_mlp_proj.weight[qkv_dim:]
                mlp_b = attn.to_qkv_mlp_proj.bias[qkv_dim:] if attn.to_qkv_mlp_proj.bias is not None else None
                fresh_mlp_in = F.linear(recomp_norm, mlp_w, mlp_b)
                fresh_mlp_act = attn.mlp_act_fn(fresh_mlp_in)

                cached_attn = bstate.single_attn_cache[g_layer]
                gidx_attn = recomp_idx.unsqueeze(-1).expand(-1, -1, cached_attn.shape[-1])
                fresh_attn = torch.gather(cached_attn, dim=1, index=gidx_attn)
                fresh_proj = attn.to_out(torch.cat([fresh_attn, fresh_mlp_act], dim=-1))

                proj_out = bstate.single_proj_cache[g_layer].clone()
                gidx_out = recomp_idx.unsqueeze(-1).expand(-1, -1, proj_out.shape[-1])
                proj_out.scatter_(dim=1, index=gidx_out, src=fresh_proj)
                bstate.single_proj_cache[g_layer] = proj_out.detach()

            hidden_states = hidden_states + mod_gate * proj_out
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)
            if split_hidden_states:
                return hidden_states[:, :n_txt], hidden_states[:, n_txt:]
            return hidden_states

        return single_fwd

    for idx_b, (blk, _) in enumerate(saved_dual):
        blk.forward = types.MethodType(make_dual_fwd(idx_b), blk)
    for idx_s, (sblk, _) in enumerate(saved_single):
        sblk.forward = types.MethodType(make_single_fwd(idx_s), sblk)
    transformer.forward = model_wrapper
    try:
        yield stats
    finally:
        transformer.forward = orig_model_fwd
        for blk, orig_fn in saved_dual:
            blk.forward = orig_fn
        for sblk, orig_fn in saved_single:
            sblk.forward = orig_fn


# ---------------------------------------------------------------------------
# 3. Vanilla RegionE (Strictly Pure PyTorch, Zero Triton, Multi-Ref ARP)
# ---------------------------------------------------------------------------

REGIONE_QWEN_GAMMA_FP16: tuple[float, ...] = tuple(
    float(torch.tensor(v, dtype=torch.float16).item())
    for v in (
        1.0186, 1.0241, 1.0236, 1.0205, 1.0298, 1.0221, 1.0248, 1.0246, 1.0269,
        1.0275, 1.0323, 1.0311, 1.0298, 1.0353, 1.0343, 1.0397, 1.0387, 1.0393,
        1.0404, 1.0458, 1.0507, 1.0418, 1.0518, 1.0426, 1.0311, 1.0068, 0.7628,
    )
)


@dataclass(frozen=True)
class RegionEConfig:
    num_inference_steps: int = 28
    warmup_step: int = 6
    post_step: int = 2
    refresh_steps: tuple[int, ...] = (16,)
    partition_threshold: float = 0.85
    cache_threshold: float = 0.03
    erosion_dilation: bool = True
    enable_avd: bool = True
    max_consecutive_avd_skips: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_inference_steps": int(self.num_inference_steps),
            "warmup_step": int(self.warmup_step),
            "post_step": int(self.post_step),
            "refresh_steps": list(self.refresh_steps),
            "partition_threshold": float(self.partition_threshold),
            "cache_threshold": float(self.cache_threshold),
            "erosion_dilation": bool(self.erosion_dilation),
            "enable_avd": bool(self.enable_avd),
            "max_consecutive_avd_skips": int(self.max_consecutive_avd_skips),
        }


def _morph_erosion_and_dilation_2d(mask_2d: torch.Tensor) -> torch.Tensor:
    k_erode = torch.zeros((1, 1, 3, 3), device=mask_2d.device, dtype=torch.float32)
    k_erode[0, 0, 1, :] = 1.0
    k_erode[0, 0, :, 1] = 1.0
    x = mask_2d.float().unsqueeze(0).unsqueeze(0)
    eroded = (F.conv2d(x, k_erode, padding=1) == k_erode.sum()).float()
    k_dilate = torch.ones((1, 1, 5, 5), device=mask_2d.device, dtype=torch.float32)
    dilated = (F.conv2d(eroded, k_dilate, padding=2) > 0).squeeze(0).squeeze(0)
    return dilated.bool()


def multiref_region_partition(
    estimated_x0: torch.Tensor,
    ref_latents_list: list[torch.Tensor],
    *,
    grid_h: int,
    grid_w: int,
    ref_grids: list[tuple[int, int]],
    threshold: float,
    erosion_dilation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-reference Adaptive Region Partition (ARP): max cosine similarity across all spatial references."""
    if estimated_x0.shape[0] != 1 or estimated_x0.shape[1] != grid_h * grid_w:
        raise ValueError(f"estimated_x0 shape {tuple(estimated_x0.shape)} != (1, {grid_h * grid_w}, C)")
    est_norm = F.normalize(estimated_x0.float(), dim=-1)
    max_sim: torch.Tensor | None = None

    for ref_lat, (rh, rw) in zip(ref_latents_list, ref_grids):
        r_ten = ref_lat if ref_lat.ndim == 3 else ref_lat.unsqueeze(0)
        c_dim = int(r_ten.shape[-1])
        if (int(rh), int(rw)) != (int(grid_h), int(grid_w)):
            r_2d = r_ten.float().view(1, int(rh), int(rw), c_dim).permute(0, 3, 1, 2)
            r_2d = F.interpolate(r_2d, size=(int(grid_h), int(grid_w)), mode="bilinear", align_corners=False)
            r_aligned = r_2d.permute(0, 2, 3, 1).reshape(1, int(grid_h * grid_w), c_dim)
        else:
            r_aligned = r_ten.float()
        sim = torch.sum(est_norm * F.normalize(r_aligned, dim=-1), dim=-1)
        max_sim = sim if max_sim is None else torch.maximum(max_sim, sim)

    assert max_sim is not None
    edited_mask = max_sim <= float(threshold)
    if erosion_dilation:
        edited_mask = _morph_erosion_and_dilation_2d(edited_mask.squeeze(0).view(int(grid_h), int(grid_w))).flatten().unsqueeze(0)

    if int(edited_mask.sum().item()) == 0:
        min_idx = int(torch.argmin(max_sim.squeeze(0)).item())
        edited_mask[0, min_idx] = True

    all_ids = torch.arange(grid_h * grid_w, device=estimated_x0.device, dtype=torch.long).unsqueeze(0)
    edited_ids = all_ids[edited_mask].reshape(1, -1)
    unedited_ids = all_ids[~edited_mask].reshape(1, -1)
    return edited_ids, unedited_ids


class _NaiveRegionEQwenAttnProcessor:
    """Strictly naive PyTorch RegionE attention processor (no Triton fused kernels)."""

    def __init__(self, layer_idx: int, orig_proc: Any, shared_state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = shared_state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)
        self.kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del encoder_hidden_states_mask
        if encoder_hidden_states is None:
            raise ValueError("RegionE Qwen processor expects encoder_hidden_states")
        action = str(self.state.get("kv_action", "none"))
        if action == "none":
            return self.orig_proc(
                attn,
                hidden_states,
                encoder_hidden_states,
                None,
                attention_mask,
                image_rotary_emb,
            )

        branch = str(self.state.get("branch", "cond"))
        seq_txt = int(encoder_hidden_states.shape[1])

        img_q = attn.to_q(hidden_states)
        img_k = attn.to_k(hidden_states)
        img_v = attn.to_v(hidden_states)

        if action == "store_full":
            self.kv_cache[branch] = (img_k.detach().clone(), img_v.detach().clone())
            full_img_k, full_img_v = img_k, img_v
        elif action == "update_local":
            k_cached, v_cached = self.kv_cache[branch]
            edited_1d = self.state["edited_ids_1d"]
            # Pure PyTorch clone + indexed overwrite (intentionally NO Triton fused linear-scatter)
            full_img_k = k_cached.clone()
            full_img_v = v_cached.clone()
            full_img_k[:, edited_1d, :] = img_k
            full_img_v[:, edited_1d, :] = img_v
            self.kv_cache[branch] = (full_img_k.detach(), full_img_v.detach())
        else:
            full_img_k, full_img_v = img_k, img_v

        txt_q = attn.add_q_proj(encoder_hidden_states)
        txt_k = attn.add_k_proj(encoder_hidden_states)
        txt_v = attn.add_v_proj(encoder_hidden_states)

        img_q = img_q.unflatten(-1, (attn.heads, -1))
        full_img_k = full_img_k.unflatten(-1, (attn.heads, -1))
        full_img_v = full_img_v.unflatten(-1, (attn.heads, -1))
        txt_q = txt_q.unflatten(-1, (attn.heads, -1))
        txt_k = txt_k.unflatten(-1, (attn.heads, -1))
        txt_v = txt_v.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_q = attn.norm_q(img_q)
        if attn.norm_k is not None:
            full_img_k = attn.norm_k(full_img_k)
        if attn.norm_added_q is not None:
            txt_q = attn.norm_added_q(txt_q)
        if attn.norm_added_k is not None:
            txt_k = attn.norm_added_k(txt_k)

        if image_rotary_emb is not None:
            from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

            full_img_freqs, txt_freqs = image_rotary_emb
            q_freqs = self.state["query_freqs"] if action == "update_local" else full_img_freqs
            img_q = apply_rotary_emb_qwen(img_q, q_freqs, use_real=False)
            full_img_k = apply_rotary_emb_qwen(full_img_k, full_img_freqs, use_real=False)
            txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
            txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)

        joint_q = torch.cat([txt_q, img_q], dim=1)
        joint_k = torch.cat([txt_k, full_img_k], dim=1)
        joint_v = torch.cat([txt_v, full_img_v], dim=1)

        from diffusers.models.attention_dispatch import dispatch_attention_fn

        joint_hs = dispatch_attention_fn(
            joint_q,
            joint_k,
            joint_v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        joint_hs = joint_hs.flatten(2, 3).to(joint_q.dtype)
        txt_out = attn.to_add_out(joint_hs[:, :seq_txt, :].contiguous())
        img_out = attn.to_out[0](joint_hs[:, seq_txt:, :].contiguous())
        if len(attn.to_out) > 1:
            img_out = attn.to_out[1](img_out)
        return img_out, txt_out


@torch.no_grad()
def run_qwen_naive_regione(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    seed: int = 0,
    cfg_spec: RegionEConfig,
    negative_prompt: str = "",
) -> tuple[Image.Image, dict[str, Any]]:
    """Run strictly naive pure-PyTorch RegionE on Qwen-Image-Edit-2509 (multi-ref ARP, zero C1/C2, zero Triton)."""
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as qwen_mod
    from diffusers.utils.torch_utils import randn_tensor
    from .qwen_runtime import _calculate_dimensions

    pipe = rt.pipe
    model = rt.model
    dev = pipe._execution_device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    del image_hashes
    req_t0 = time.perf_counter()

    # Native frontend (strictly no C1+C2 cache)
    t_pre0 = time.perf_counter()
    vae_area = rt.height * rt.width
    multiple_of = pipe.vae_scale_factor * 2
    width = rt.width // multiple_of * multiple_of
    height = rt.height // multiple_of * multiple_of
    condition_images: list[Image.Image] = []
    vae_tensors: list[torch.Tensor] = []
    vae_image_sizes: list[tuple[int, int]] = []
    for img in images:
        iw, ih = img.size
        cw, ch = _calculate_dimensions(qwen_mod.CONDITION_IMAGE_SIZE, iw / ih)
        vw, vh = _calculate_dimensions(vae_area, iw / ih)
        condition_images.append(pipe.image_processor.resize(img, ch, cw))
        vae_image_sizes.append((vw, vh))
        vae_tensors.append(pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2))
    preprocess_s = time.perf_counter() - t_pre0

    t_enc0 = time.perf_counter()
    do_true_cfg = rt.cfg > 1.0 and negative_prompt is not None
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=condition_images, prompt=prompt, device=dev, num_images_per_prompt=1, max_sequence_length=1024
    )
    if do_true_cfg:
        negative_prompt_embeds, negative_prompt_embeds_mask = pipe.encode_prompt(
            image=condition_images, prompt=negative_prompt, device=dev, num_images_per_prompt=1, max_sequence_length=1024
        )
    else:
        negative_prompt_embeds, negative_prompt_embeds_mask = None, None
    encode_prompt_s = time.perf_counter() - t_enc0

    t_vae0 = time.perf_counter()
    dtype = prompt_embeds.dtype
    generator = torch.Generator("cpu").manual_seed(int(seed))
    num_channels_latents = model.config.in_channels // 4
    latents, image_latents = pipe.prepare_latents(
        vae_tensors, 1, num_channels_latents, height, width, dtype, dev, generator, None
    )
    vae_encode_s = time.perf_counter() - t_vae0

    n_steps = int(cfg_spec.num_inference_steps)
    full_img_shapes = [
        [
            (1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2),
            *[(1, vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2) for vw, vh in vae_image_sizes],
        ]
    ]
    sigmas = np.linspace(1.0, 1.0 / n_steps, n_steps)
    mu = qwen_mod.calculate_shift(
        latents.shape[1],
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = qwen_mod.retrieve_timesteps(pipe.scheduler, n_steps, dev, sigmas=sigmas, mu=mu)
    pipe._num_timesteps = len(timesteps)
    pipe.scheduler.set_begin_index(0)
    frontend_s = time.perf_counter() - req_t0

    noisy_h = height // pipe.vae_scale_factor // 2
    noisy_w = width // pipe.vae_scale_factor // 2
    n_noisy = int(latents.shape[1])
    n_refs_tok = int(image_latents.shape[1])
    full_img_tok = n_noisy + n_refs_tok
    ref_grids = [(vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2) for vw, vh in vae_image_sizes]
    ref_slices: list[torch.Tensor] = []
    off = 0
    for rh, rw in ref_grids:
        sz = rh * rw
        ref_slices.append(image_latents[:, off : off + sz, :])
        off += sz

    partition_step = int(cfg_spec.warmup_step) - 1
    smooth_start = n_steps - int(cfg_spec.post_step)
    has_local_window = partition_step + 1 < smooth_start
    forced_steps = {int(s) - 1 for s in cfg_spec.refresh_steps if partition_step < (int(s) - 1) < smooth_start}
    merge_steps = sorted({*forced_steps, smooth_start})

    shared_state: dict[str, Any] = {
        "kv_action": "none",
        "branch": "cond",
        "edited_ids_1d": None,
        "query_freqs": None,
        "full_img_tok": full_img_tok,
    }
    orig_model_fwd = model.forward
    saved_procs: list[tuple[Any, Any]] = []
    for layer_i, blk in enumerate(model.transformer_blocks):
        saved_procs.append((blk, blk.attn.processor))
        blk.attn.processor = _NaiveRegionEQwenAttnProcessor(layer_i, blk.attn.processor, shared_state)

    def regione_model_forward(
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
        del txt_seq_lens
        hs = model.img_in(hidden_states)
        is_local = str(shared_state.get("kv_action")) == "update_local"
        zero_cond_t = bool(getattr(model, "zero_cond_t", False))
        ts = timestep.to(hs.dtype)
        if zero_cond_t:
            ts = torch.cat([ts, ts * 0], dim=0)
            if is_local:
                modulate_index = torch.zeros((hs.shape[0], hs.shape[1]), device=ts.device, dtype=torch.int)
            else:
                modulate_index = torch.tensor(
                    [
                        [0] * int(math.prod(sample[0])) + [1] * sum(int(math.prod(s)) for s in sample[1:])
                        for sample in full_img_shapes
                    ],
                    device=ts.device,
                    dtype=torch.int,
                )
        else:
            modulate_index = None

        enc = model.txt_in(model.txt_norm(encoder_hidden_states))
        text_seq_len, _, enc_mask = _compute_text_seq_len_from_mask_compat(enc, encoder_hidden_states_mask)
        g_in = guidance.to(hs.dtype) * 1000 if guidance is not None else None
        temb = model.time_text_embed(ts, hs, additional_t_cond) if g_in is None else model.time_text_embed(ts, g_in, hs, additional_t_cond)

        image_rotary_emb = model.pos_embed(full_img_shapes, max_txt_seq_len=text_seq_len, device=hs.device)
        if is_local:
            shared_state["query_freqs"] = image_rotary_emb[0][shared_state["edited_ids_1d"]]

        akw = attention_kwargs.copy() if attention_kwargs is not None else {}
        if enc_mask is not None:
            kv_img_len = full_img_tok if is_local else int(hs.shape[1])
            img_mask = torch.ones((hs.shape[0], kv_img_len), dtype=torch.bool, device=hs.device)
            akw["attention_mask"] = torch.cat([enc_mask, img_mask], dim=1)

        for idx_b, blk in enumerate(model.transformer_blocks):
            enc, hs = blk(
                hidden_states=hs,
                encoder_hidden_states=enc,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=akw,
                modulate_index=modulate_index,
            )
            if controlnet_block_samples is not None:
                interval = int(math.ceil(len(model.transformer_blocks) / len(controlnet_block_samples)))
                hs = hs + controlnet_block_samples[idx_b // interval]

        temb_out = temb.chunk(2, dim=0)[0] if zero_cond_t else temb
        hs = model.norm_out(hs, temb_out)
        out = model.proj_out(hs)
        if not return_dict:
            return (out,)
        return Transformer2DModelOutput(sample=out)

    model.forward = regione_model_forward

    edited_ids: torch.Tensor | None = None
    unedited_ids: torch.Tensor | None = None
    unedited_latents: torch.Tensor | None = None
    vel_cache: torch.Tensor | None = None
    avd_accum = 1.0
    consec_avd_skips = 0
    prev_t: float | None = None
    sched_sigmas = pipe.scheduler.sigmas

    full_steps_n = 0
    local_steps_n = 0
    avd_hits_n = 0

    def _gather(ten: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if ids.shape[1] == 0:
            return ten[:, :0, :]
        return torch.gather(ten, 1, ids.unsqueeze(-1).expand(-1, -1, ten.shape[-1]))

    def _merge(ed_lat: torch.Tensor) -> torch.Tensor:
        assert edited_ids is not None and unedited_ids is not None and unedited_latents is not None
        merged = ed_lat.new_zeros((ed_lat.shape[0], n_noisy, ed_lat.shape[-1]))
        merged.scatter_(1, edited_ids.unsqueeze(-1).expand_as(ed_lat), ed_lat)
        if unedited_ids.shape[1] > 0:
            merged.scatter_(1, unedited_ids.unsqueeze(-1).expand_as(unedited_latents), unedited_latents)
        return merged

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_den0 = time.perf_counter()
    try:
        for step_i, t in enumerate(timesteps):
            cur_t = float(t.detach().float().item())
            if step_i in merge_steps and int(latents.shape[1]) != n_noisy:
                latents = _merge(latents)

            is_local = (
                has_local_window
                and (step_i > partition_step)
                and (step_i < smooth_start)
                and (step_i not in forced_steps)
            )
            if has_local_window and (step_i == partition_step or step_i in forced_steps):
                kv_action = "store_full"
            elif is_local:
                kv_action = "update_local"
            else:
                kv_action = "none"
            shared_state["kv_action"] = kv_action

            compute_step = True
            avd_ratio = 1.0
            if (
                cfg_spec.enable_avd
                and is_local
                and step_i > int(cfg_spec.warmup_step)
                and prev_t is not None
                and step_i - 1 < len(REGIONE_QWEN_GAMMA_FP16)
                and consec_avd_skips < int(cfg_spec.max_consecutive_avd_skips)
            ):
                ratio = REGIONE_QWEN_GAMMA_FP16[step_i - 1] * (1.0 + (cur_t - prev_t) / 1000.0)
                if ratio < 1.0:
                    cand_acc = avd_accum * ratio
                    err = 1.0 - cand_acc
                    if err <= float(cfg_spec.cache_threshold) and vel_cache is not None:
                        avd_accum = cand_acc
                        avd_ratio = ratio
                        compute_step = False
                    else:
                        avd_accum = 1.0
                else:
                    avd_accum = 1.0
            else:
                avd_accum = 1.0

            if not compute_step and vel_cache is not None:
                c_vel = vel_cache
                if int(c_vel.shape[1]) != int(latents.shape[1]):
                    assert edited_ids is not None
                    c_vel = _gather(c_vel, edited_ids)
                noise_pred = c_vel * avd_ratio
                vel_cache = noise_pred.detach()
                avd_hits_n += 1
                consec_avd_skips += 1
            else:
                consec_avd_skips = 0
                latent_model_input = latents if is_local else torch.cat([latents, image_latents], dim=1)
                ts_arg = t.expand(latents.shape[0]).to(latents.dtype)
                shared_state["branch"] = "cond"
                noise_pred = model(
                    hidden_states=latent_model_input,
                    timestep=ts_arg / 1000.0,
                    guidance=None,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    encoder_hidden_states=prompt_embeds,
                    return_dict=False,
                )[0][:, : latents.size(1)]
                if do_true_cfg:
                    shared_state["branch"] = "uncond"
                    neg_pred = model(
                        hidden_states=latent_model_input,
                        timestep=ts_arg / 1000.0,
                        guidance=None,
                        encoder_hidden_states_mask=negative_prompt_embeds_mask,
                        encoder_hidden_states=negative_prompt_embeds,
                        return_dict=False,
                    )[0][:, : latents.size(1)]
                    comb = neg_pred + rt.cfg * (noise_pred - neg_pred)
                    c_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                    n_norm = torch.norm(comb, dim=-1, keepdim=True).clamp_min(1e-8)
                    noise_pred = comb * (c_norm / n_norm)
                vel_cache = noise_pred.detach()
                if is_local:
                    local_steps_n += 1
                else:
                    full_steps_n += 1

            pre_latents = latents
            normal_next = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if kv_action == "store_full":
                sigma = sched_sigmas[step_i].to(device=latents.device, dtype=latents.dtype)
                if step_i == partition_step:
                    final_s = sched_sigmas[-1].to(device=latents.device, dtype=latents.dtype)
                    est_x0 = pre_latents + (final_s - sigma) * noise_pred
                    edited_ids, unedited_ids = multiref_region_partition(
                        est_x0,
                        ref_slices,
                        grid_h=noisy_h,
                        grid_w=noisy_w,
                        ref_grids=ref_grids,
                        threshold=float(cfg_spec.partition_threshold),
                        erosion_dilation=bool(cfg_spec.erosion_dilation),
                    )
                    shared_state["edited_ids_1d"] = edited_ids.squeeze(0)
                assert edited_ids is not None and unedited_ids is not None
                target_merge = next(ms for ms in merge_steps if ms > step_i)
                t_sigma = sched_sigmas[target_merge].to(device=latents.device, dtype=latents.dtype)
                if unedited_ids.shape[1] > 0:
                    unedited_latents = _gather(pre_latents, unedited_ids) + (t_sigma - sigma) * _gather(
                        noise_pred, unedited_ids
                    )
                else:
                    unedited_latents = _gather(pre_latents, unedited_ids)
                latents = _gather(normal_next, edited_ids)
            else:
                latents = normal_next
            prev_t = cur_t

        if int(latents.shape[1]) != n_noisy:
            latents = _merge(latents)
    finally:
        model.forward = orig_model_fwd
        for blk, orig_p in saved_procs:
            blk.attn.processor = orig_p

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    denoise_s = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    unpacked = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor).to(pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(unpacked.device, unpacked.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
        unpacked.device, unpacked.dtype
    )
    unpacked = unpacked / latents_std + latents_mean
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0][:, :, 0]
    out_image = pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    vae_decode_s = time.perf_counter() - t_dec0
    total_s = time.perf_counter() - req_t0

    edited_tok = int(edited_ids.shape[1]) if edited_ids is not None else n_noisy
    edited_ratio = float(edited_tok / max(1, n_noisy))
    full_seq_len = max(1, n_noisy + n_refs_tok)
    local_frac = float(edited_tok / full_seq_len)
    eff_mac_spd = float(n_steps / max(1e-6, full_steps_n + local_steps_n * (0.65 * local_frac + 0.35 * (local_frac ** 1.0))))
    gc.collect()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return out_image, {
        "arm": "RegionE",
        "theoretical_macs_speedup": eff_mac_spd,
        "timings": {
            "preprocess_s": preprocess_s,
            "encode_prompt_s": encode_prompt_s,
            "vae_encode_s": vae_encode_s,
            "frontend_s": frontend_s,
            "denoise_s": denoise_s,
            "vae_decode_s": vae_decode_s,
            "total_request_s": total_s,
        },
        "regione_stats": {
            "edited_tokens": edited_tok,
            "total_noisy_tokens": n_noisy,
            "total_ref_tokens": n_refs_tok,
            "edited_ratio": round(edited_ratio, 4),
            "full_steps": int(full_steps_n),
            "local_compute_steps": int(local_steps_n),
            "avd_reuse_steps": int(avd_hits_n),
            "config": cfg_spec.to_dict(),
        },
        "peak_vram_mib": peak_vram_mib,
    }


class _NaiveRegionEFlux2DualProcessor:
    """Pure PyTorch RegionE dual-stream processor for FLUX.2-klein-4B (zero Triton)."""

    def __init__(self, layer_idx: int, orig_proc: Any, shared_state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = shared_state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)
        self.kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb

        action = str(self.state.get("kv_action", "none"))
        if action == "none" or encoder_hidden_states is None:
            return self.orig_proc(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)

        q, k, v, enc_q, enc_k, enc_v = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        if action == "store_full":
            self.kv_cache = (k.detach().clone(), v.detach().clone())
            full_k, full_v = k, v
        elif action == "update_local":
            assert self.kv_cache is not None
            kc, vc = self.kv_cache
            ed = self.state["edited_ids_1d"]
            full_k = kc.clone()
            full_v = vc.clone()
            full_k[:, ed, :] = k
            full_v[:, ed, :] = v
            self.kv_cache = (full_k.detach(), full_v.detach())
        else:
            full_k, full_v = k, v

        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        full_k = attn.norm_k(full_k.unflatten(-1, (attn.heads, -1)))
        full_v = full_v.unflatten(-1, (attn.heads, -1))

        enc_q = attn.norm_added_q(enc_q.unflatten(-1, (attn.heads, -1)))
        enc_k = attn.norm_added_k(enc_k.unflatten(-1, (attn.heads, -1)))
        enc_v = enc_v.unflatten(-1, (attn.heads, -1))

        joint_q = torch.cat([enc_q, q], dim=1)
        joint_k = torch.cat([enc_k, full_k], dim=1)
        joint_v = torch.cat([enc_v, full_v], dim=1)

        if action == "update_local":
            joint_q = apply_rotary_emb(joint_q, self.state["compact_concat_rot"], sequence_dim=1)
            joint_k = apply_rotary_emb(joint_k, self.state["full_concat_rot"], sequence_dim=1)
        elif image_rotary_emb is not None:
            joint_q = apply_rotary_emb(joint_q, image_rotary_emb, sequence_dim=1)
            joint_k = apply_rotary_emb(joint_k, image_rotary_emb, sequence_dim=1)

        out = dispatch_attention_fn(
            joint_q,
            joint_k,
            joint_v,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(joint_q.dtype)
        n_txt = int(encoder_hidden_states.shape[1])
        enc_out, hs_out = out.split_with_sizes([n_txt, out.shape[1] - n_txt], dim=1)
        enc_out = attn.to_add_out(enc_out)
        hs_out = attn.to_out[0](hs_out)
        hs_out = attn.to_out[1](hs_out)
        return hs_out, enc_out


class _NaiveRegionEFlux2SingleProcessor:
    """Pure PyTorch RegionE single-stream processor for FLUX.2-klein-4B (zero Triton)."""

    def __init__(self, layer_idx: int, orig_proc: Any, shared_state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = shared_state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)
        self.img_kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb

        action = str(self.state.get("kv_action", "none"))
        if action == "none":
            return self.orig_proc(attn, hidden_states, attention_mask, image_rotary_emb)

        n_txt = int(self.state["num_txt"])
        qkv_mlp = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden = torch.split(
            qkv_mlp, [3 * int(attn.inner_dim), int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
        )
        q, k, v = qkv.chunk(3, dim=-1)
        txt_k, img_k = k[:, :n_txt], k[:, n_txt:]
        txt_v, img_v = v[:, :n_txt], v[:, n_txt:]

        if action == "store_full":
            self.img_kv_cache = (img_k.detach().clone(), img_v.detach().clone())
            full_img_k, full_img_v = img_k, img_v
        elif action == "update_local":
            assert self.img_kv_cache is not None
            kc, vc = self.img_kv_cache
            ed = self.state["edited_ids_1d"]
            full_img_k = kc.clone()
            full_img_v = vc.clone()
            full_img_k[:, ed, :] = img_k
            full_img_v[:, ed, :] = img_v
            self.img_kv_cache = (full_img_k.detach(), full_img_v.detach())
        else:
            full_img_k, full_img_v = img_k, img_v

        full_k = torch.cat([txt_k, full_img_k], dim=1)
        full_v = torch.cat([txt_v, full_img_v], dim=1)

        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        full_k = attn.norm_k(full_k.unflatten(-1, (attn.heads, -1)))
        full_v = full_v.unflatten(-1, (attn.heads, -1))

        if action == "update_local":
            q = apply_rotary_emb(q, self.state["compact_concat_rot"], sequence_dim=1)
            full_k = apply_rotary_emb(full_k, self.state["full_concat_rot"], sequence_dim=1)
        elif image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            full_k = apply_rotary_emb(full_k, image_rotary_emb, sequence_dim=1)

        out = dispatch_attention_fn(
            q,
            full_k,
            full_v,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(q.dtype)
        mlp_act = attn.mlp_act_fn(mlp_hidden)
        return attn.to_out(torch.cat([out, mlp_act], dim=-1))


@torch.no_grad()
def run_flux2_naive_regione(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    height: int = 512,
    width: int = 512,
    seed: int = 0,
    partition_threshold: float = 0.85,
    erosion_dilation: bool = True,
) -> dict[str, Any]:
    """Run minimal 4-step pure-PyTorch RegionE (without AVD, zero C1, zero Triton) on FLUX.2-klein-4B."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    del image_hashes
    dev = pipe._execution_device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    req_t0 = time.perf_counter()

    # Native frontend (strictly no C1 cache)
    t_pre0 = time.perf_counter()
    for img in images:
        pipe.image_processor.check_image_input(img)
    multiple_of = pipe.vae_scale_factor * 2
    target_dims: list[tuple[int, int]] = []
    pre_tensors: list[torch.Tensor] = []
    for img in images:
        iw, ih = img.size
        if iw * ih > 1024 * 1024:
            img_r = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
            iw, ih = img_r.size
        else:
            img_r = img
        iw = (iw // multiple_of) * multiple_of
        ih = (ih // multiple_of) * multiple_of
        target_dims.append((ih, iw))
        pre_tensors.append(pipe.image_processor.preprocess(img_r, height=ih, width=iw, resize_mode="crop"))
    preprocess_s = time.perf_counter() - t_pre0

    gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(seed))
    t_vae0 = time.perf_counter()
    packed_refs: list[torch.Tensor] = []
    ref_ids_list: list[torch.Tensor] = []
    ref_grids: list[tuple[int, int]] = []
    for k, img_t in enumerate(pre_tensors):
        lat_4d = pipe._encode_vae_image(image=img_t.to(device=dev, dtype=pipe.vae.dtype), generator=gen)
        _, _, h_lat, w_lat = lat_4d.shape
        packed_refs.append(pipe._pack_latents(lat_4d))  # [1, L_k, C]
        t_coord = torch.tensor([10 + 10 * k], dtype=torch.long)
        x_ids = torch.cartesian_prod(t_coord, torch.arange(h_lat), torch.arange(w_lat), torch.arange(1))
        ref_ids_list.append(x_ids.unsqueeze(0).to(dev))
        ref_grids.append((int(h_lat), int(w_lat)))
    vae_encode_s = time.perf_counter() - t_vae0

    t_txt0 = time.perf_counter()
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt, device=dev, num_images_per_prompt=1, max_sequence_length=512, text_encoder_out_layers=(9, 18, 27)
    )
    text_encode_s = time.perf_counter() - t_txt0

    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1, num_latents_channels=num_channels_latents, height=height, width=width,
        dtype=prompt_embeds.dtype, device=dev, generator=gen, latents=None,
    )
    n_steps = 4
    sigmas = np.linspace(1.0, 1.0 / n_steps, n_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = int(latents.shape[1])
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=n_steps)
    timesteps, n_steps = retrieve_timesteps(pipe.scheduler, n_steps, dev, sigmas=sigmas, mu=mu)
    pipe.scheduler.set_begin_index(0)
    frontend_s = time.perf_counter() - req_t0

    noisy_h = int(height) // multiple_of
    noisy_w = int(width) // multiple_of
    lat_ids_3d = latent_ids if latent_ids.ndim == 3 else latent_ids.unsqueeze(0)
    full_img_ids_3d = torch.cat([lat_ids_3d, *ref_ids_list], dim=1)
    txt_ids_3d = text_ids if text_ids.ndim == 3 else text_ids.unsqueeze(0)
    full_concat_rot = pipe.transformer.pos_embed(torch.cat([txt_ids_3d[0], full_img_ids_3d[0]], dim=0))

    shared_state: dict[str, Any] = {
        "kv_action": "none",
        "num_txt": int(prompt_embeds.shape[1]),
        "edited_ids_1d": None,
        "full_concat_rot": full_concat_rot,
        "compact_concat_rot": full_concat_rot,
    }
    saved_dual: list[tuple[Any, Any]] = []
    saved_single: list[tuple[Any, Any]] = []
    for li, blk in enumerate(pipe.transformer.transformer_blocks):
        saved_dual.append((blk, blk.attn.processor))
        blk.attn.processor = _NaiveRegionEFlux2DualProcessor(li, blk.attn.processor, shared_state)
    for si, sblk in enumerate(pipe.transformer.single_transformer_blocks):
        saved_single.append((sblk, sblk.attn.processor))
        sblk.attn.processor = _NaiveRegionEFlux2SingleProcessor(si, sblk.attn.processor, shared_state)

    edited_ids: torch.Tensor | None = None
    unedited_ids: torch.Tensor | None = None
    unedited_latents: torch.Tensor | None = None
    sched_sigmas = pipe.scheduler.sigmas
    full_steps_n = 0
    local_steps_n = 0

    def _gather(ten: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if ids.shape[1] == 0:
            return ten[:, :0, :]
        return torch.gather(ten, 1, ids.unsqueeze(-1).expand(-1, -1, ten.shape[-1]))

    def _merge(ed_lat: torch.Tensor) -> torch.Tensor:
        assert edited_ids is not None and unedited_ids is not None and unedited_latents is not None
        merged = ed_lat.new_zeros((ed_lat.shape[0], image_seq_len, ed_lat.shape[-1]))
        merged.scatter_(1, edited_ids.unsqueeze(-1).expand_as(ed_lat), ed_lat)
        if unedited_ids.shape[1] > 0:
            merged.scatter_(1, unedited_ids.unsqueeze(-1).expand_as(unedited_latents), unedited_latents)
        return merged

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_den0 = time.perf_counter()
    try:
        for step_i, t in enumerate(timesteps):
            if step_i == n_steps - 1 and int(latents.shape[1]) != image_seq_len:
                latents = _merge(latents)

            if step_i == 0:
                kv_action = "store_full"
                is_local = False
            elif step_i < n_steps - 1:
                kv_action = "update_local"
                is_local = True
            else:
                kv_action = "none"
                is_local = False
            shared_state["kv_action"] = kv_action

            if is_local:
                assert edited_ids is not None
                ed_1d = edited_ids.squeeze(0)
                cur_img_ids = lat_ids_3d[:, ed_1d, :]
                shared_state["compact_concat_rot"] = pipe.transformer.pos_embed(torch.cat([txt_ids_3d[0], cur_img_ids[0]], dim=0))
                model_inp = latents.to(pipe.transformer.dtype)
                local_steps_n += 1
            else:
                cur_img_ids = full_img_ids_3d
                model_inp = torch.cat([latents, *packed_refs], dim=1).to(pipe.transformer.dtype)
                full_steps_n += 1

            ts = t.expand(latents.shape[0]).to(latents.dtype)
            noise_pred = pipe.transformer(
                hidden_states=model_inp,
                timestep=ts / 1000.0,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=txt_ids_3d,
                img_ids=cur_img_ids,
                return_dict=False,
            )[0][:, : latents.shape[1]]

            pre_latents = latents
            normal_next = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if step_i == 0:
                sigma = sched_sigmas[0].to(device=latents.device, dtype=latents.dtype)
                final_s = sched_sigmas[-1].to(device=latents.device, dtype=latents.dtype)
                est_x0 = pre_latents + (final_s - sigma) * noise_pred
                edited_ids, unedited_ids = multiref_region_partition(
                    est_x0,
                    packed_refs,
                    grid_h=noisy_h,
                    grid_w=noisy_w,
                    ref_grids=ref_grids,
                    threshold=float(partition_threshold),
                    erosion_dilation=bool(erosion_dilation),
                )
                shared_state["edited_ids_1d"] = edited_ids.squeeze(0)
                target_s = sched_sigmas[n_steps - 1].to(device=latents.device, dtype=latents.dtype)
                if unedited_ids.shape[1] > 0:
                    unedited_latents = _gather(pre_latents, unedited_ids) + (target_s - sigma) * _gather(
                        noise_pred, unedited_ids
                    )
                else:
                    unedited_latents = _gather(pre_latents, unedited_ids)
                latents = _gather(normal_next, edited_ids)
            else:
                latents = normal_next

        if int(latents.shape[1]) != image_seq_len:
            latents = _merge(latents)
    finally:
        for blk, orig_p in saved_dual:
            blk.attn.processor = orig_p
        for sblk, orig_p in saved_single:
            sblk.attn.processor = orig_p

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    denoise_s = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    unpacked = pipe._unpack_latents_with_ids(latents, latent_ids)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked.device, unpacked.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        unpacked.device, unpacked.dtype
    )
    unpacked = pipe._unpatchify_latents(unpacked * bn_std + bn_mean)
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0]
    out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    vae_decode_s = time.perf_counter() - t_dec0
    total_s = time.perf_counter() - req_t0

    edited_tok = int(edited_ids.shape[1]) if edited_ids is not None else image_seq_len
    n_refs_tok = sum(int(p.shape[1]) for p in packed_refs)
    full_seq_len = max(1, image_seq_len + n_refs_tok)
    local_frac = float(edited_tok / full_seq_len)
    eff_mac_spd = float(n_steps / max(1e-6, full_steps_n + local_steps_n * local_frac))
    gc.collect()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "image": out_img,
        "rgb_sha256": rgb_sha256(out_img),
        "theoretical_macs_speedup": eff_mac_spd,
        "timings": {
            "preprocess_s": preprocess_s,
            "vae_encode_s": vae_encode_s,
            "qwen3_text_encode_s": text_encode_s,
            "frontend_s": frontend_s,
            "denoise_s": denoise_s,
            "vae_decode_s": vae_decode_s,
            "total_request_s": total_s,
        },
        "regione_stats": {
            "port": "4-step minimal without AVD",
            "edited_tokens": edited_tok,
            "total_noisy_tokens": image_seq_len,
            "total_ref_tokens": n_refs_tok,
            "edited_ratio": round(float(edited_tok / max(1, image_seq_len)), 4),
            "full_steps": int(full_steps_n),
            "local_compute_steps": int(local_steps_n),
            "avd_reuse_steps": 0,
            "partition_threshold": float(partition_threshold),
        },
        "peak_vram_mib": peak_vram_mib,
    }


def run_flux2_cachedit(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    height: int,
    width: int,
    seed: int,
    cfg_spec: DBCacheConfig,
) -> dict[str, Any]:
    """Run strictly naive Vanilla Cache-DiT (DBCache, no C1, no Triton) on FLUX.2-klein-4B."""
    from .flux2_runtime import run_flux2_request

    with install_flux2_cachedit(pipe.transformer, cfg_spec=cfg_spec, num_steps=4) as dc_stats:
        res = run_flux2_request(
            pipe,
            images=images,
            image_hashes=image_hashes,
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=4,
            seed=seed,
            use_c1_cache=False,
            uninstrumented=True,
        )
    dc_sum = dc_stats.summary()
    res["cachedit_stats"] = dc_sum
    res["theoretical_macs_speedup"] = float(dc_sum["effective_mac_speedup"])
    return res


def run_flux2_online_plus_cachedit(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    height: int,
    width: int,
    seed: int,
    cross_bank: Any,
    sketch_banks: list[Any],
    cross_cfg: Any,
    dbcache_cfg: DBCacheConfig,
    c1_cache: Any = None,
    use_c1_cache: bool = True,
    packed_int8: bool = True,
    num_inference_steps: int = 4,
) -> dict[str, Any]:
    """Orthogonal composition: Online-PerRef Pre-RoPE SCA + Vanilla DBCache step skipping on FLUX.2."""
    from .flux2_runtime import run_flux2_request
    from .v2_helpers import make_gpu_observer

    dev = pipe._execution_device
    n_dual = len(pipe.transformer.transformer_blocks)
    n_single = len(pipe.transformer.single_transformer_blocks)
    total_blocks = n_dual + n_single
    fn = max(1, min(int(dbcache_cfg.fn_blocks), max(1, total_blocks - 1)))
    bn = max(0, min(int(dbcache_cfg.bn_blocks), max(0, total_blocks - fn)))
    eff_cfg = DBCacheConfig(
        fn_blocks=fn,
        bn_blocks=bn,
        max_warmup_steps=int(dbcache_cfg.max_warmup_steps),
        max_continuous_cached_steps=int(dbcache_cfg.max_continuous_cached_steps),
        residual_diff_threshold=float(dbcache_cfg.residual_diff_threshold),
    )
    dc_stats = DBCacheStats(model="flux2-klein-4b", config=eff_cfg, total_blocks=total_blocks)
    obs = make_gpu_observer(cross_cfg, sketch_banks, len(images), dev)
    res = run_flux2_request(
        pipe,
        images=images,
        image_hashes=image_hashes,
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=int(num_inference_steps),
        seed=seed,
        use_c1_cache=use_c1_cache,
        c1_cache=c1_cache,
        supply_mode="async_h2d_int8",
        cross_bank=cross_bank,
        packed_int8=packed_int8,
        online_observer=obs,
        dbcache_cfg=eff_cfg,
        dbcache_stats=dc_stats,
        dbcache_force_steps=frozenset({int(cross_cfg.probe_step)}),
    )
    dc_sum = dc_stats.summary()
    online_mac_spd = float(res.get("theoretical_macs_speedup", 1.0))
    db_mac_spd = float(dc_sum["effective_mac_speedup"])
    res["online_only_macs_speedup"] = online_mac_spd
    res["cachedit_stats"] = dc_sum
    res["theoretical_macs_speedup"] = float(online_mac_spd * db_mac_spd)
    return res


def run_qwen_cachedit(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cfg_spec: DBCacheConfig,
    num_steps: int = TOTAL_STEPS,
    branches: int | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Run strictly naive Vanilla Cache-DiT (DBCache, no C1+C2, no Triton) on Qwen-Image-Edit-2509."""
    from .qwen_runtime import build_qwen_schedule

    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    sched = build_qwen_schedule("Native", len(images), steps=int(num_steps), branches=eff_branches)
    cfg_enabled = eff_branches > 1
    with install_qwen_cachedit(
        rt.model, cfg_spec=cfg_spec, num_steps=int(num_steps), cfg=cfg_enabled
    ) as dc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            seed=seed,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
        )
    dc_sum = dc_stats.summary()
    stats["cachedit_stats"] = dc_sum
    stats["theoretical_macs_speedup"] = float(dc_sum["effective_mac_speedup"])
    return img, stats


def _collect_qwen_aging_and_refresh(cross_cfg: Any, num_steps: int) -> tuple[list[int], tuple[int, ...]]:
    n_steps = int(num_steps)
    h_ages: list[int] = []
    h0 = max(0, int(getattr(cross_cfg, "handoff_age", 0) or 0))
    if h0 > 0:
        h_ages.append(h0)
    h_tier = getattr(cross_cfg, "handoff_age_by_tier", None)
    if h_tier:
        for h_val in h_tier:
            if h_val is not None and int(h_val) > 0:
                h_ages.append(int(h_val))
    refresh_steps = tuple(
        sorted({int(r) for r in (getattr(cross_cfg, "refresh_steps", ()) or ()) if 0 <= int(r) < n_steps})
    )
    return h_ages, refresh_steps


def _build_qwen_online_force_steps(
    cross_cfg: Any,
    num_steps: int,
    *,
    include_anchor_and_cross_start: bool = False,
) -> frozenset[int]:
    n_steps = int(num_steps)
    pstep = int(cross_cfg.probe_step)
    force_steps = {pstep}
    h_ages, refresh_steps = _collect_qwen_aging_and_refresh(cross_cfg, n_steps)
    force_steps.update(refresh_steps)
    # On few-step distilled models (e.g. 8-step Lightning), static expansion of both
    # primary and late25 fallback transitions starves CacheDiT/TeaCache of every step.
    # Live anchor captures and regime transitions are enforced via force_compute_fn & active_sig_fn.
    if n_steps <= 12:
        return frozenset(force_steps)

    late25_s = 22 if n_steps == TOTAL_STEPS else max(pstep + 1, (3 * n_steps) // 4)
    cand_starts = [int(cross_cfg.reuse_start_cross), late25_s]
    t_starts = getattr(cross_cfg, "tiered_start_steps", None)
    if t_starts:
        cand_starts.extend(int(x) for x in t_starts)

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
    return frozenset(force_steps)


def run_qwen_online_plus_cachedit(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cross_bank: Any,
    sketch_banks: list[Any],
    cross_cfg: Any,
    dbcache_cfg: DBCacheConfig,
    frontend_cache: Any = None,
    use_c1_cache: bool = True,
    use_c2_vit_cache: bool = True,
    packed_int8: bool = True,
    num_steps: int = TOTAL_STEPS,
    branches: int | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Run orthogonal composition: Online-PerRef (spatial/ref KV reuse) + Cache-DiT (temporal middle-block skip)."""
    from .qwen_runtime import build_qwen_schedule
    from .v2_helpers import make_gpu_observer

    dev = rt.pipe._execution_device
    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    sched = build_qwen_schedule("Native", len(images), steps=int(num_steps), branches=eff_branches)
    obs = make_gpu_observer(cross_cfg, sketch_banks, len(images), dev)
    cfg_enabled = eff_branches > 1

    h_ages, refresh_steps = _collect_qwen_aging_and_refresh(cross_cfg, int(num_steps))
    has_kind_transitions = bool(h_ages or refresh_steps)
    force_steps = _build_qwen_online_force_steps(
        cross_cfg, int(num_steps), include_anchor_and_cross_start=False
    )

    def _active_sig() -> Any:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is None:
            return None
        if has_kind_transitions:
            return (
                ctx.schedule.fresh_refs_for_call(ctx.call),
                ctx.schedule.retired_refs_for_call(ctx.call),
                tuple((rk, kind) for rk, kind, _ in ctx.schedule.cached_refs_for_call(ctx.call, 0)),
            )
        return (ctx.schedule.fresh_refs_for_call(ctx.call), ctx.schedule.retired_refs_for_call(ctx.call))

    def _noisy_tok() -> int | None:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is None or not ctx.group_sizes:
            return None
        return int(ctx.group_sizes[0])

    omitted_n2_macs = {"val": 0}
    n_blocks_q = len(rt.model.transformer_blocks) if hasattr(rt.model, "transformer_blocks") else 0
    mn_blocks_q = max(0, n_blocks_q - int(dbcache_cfg.fn_blocks) - int(dbcache_cfg.bn_blocks))

    def _on_skip() -> None:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is not None and ctx.ring_buf is not None:
            ctx.ring_buf.release_call(ctx.call)
        if ctx is not None and ctx.group_sizes and mn_blocks_q > 0 and n_blocks_q > 0:
            from .qwen_runtime import per_ref_qwen_call_macs

            fresh_refs = ctx.schedule.fresh_refs_for_call(ctx.call)
            retired_set = set(ctx.schedule.retired_refs_for_call(ctx.call))
            kv_refs = tuple(k for k in range(len(ctx.group_sizes) - 1) if k not in retired_set)
            n_txt = int(getattr(ctx, "n_text", 0) or 0)
            cm = per_ref_qwen_call_macs(
                rt.model, ctx.group_sizes, fresh_refs, n_txt, batch=1, active_kv_refs=kv_refs
            )
            omitted_n2_macs["val"] += int(mn_blocks_q * int(cm["per_block_total"]))

    def _needs_within_capture() -> bool:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is None or ctx.call < 0:
            return False
        return bool(ctx.schedule.within_capture_refs_for_call(ctx.call))

    with install_qwen_cachedit(
        rt.model,
        cfg_spec=dbcache_cfg,
        num_steps=int(num_steps),
        cfg=cfg_enabled,
        force_compute_steps=force_steps,
        force_compute_fn=_needs_within_capture,
        active_sig_fn=_active_sig,
        noisy_token_count_fn=_noisy_tok,
        on_skip_callback=_on_skip,
    ) as dc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            supply_mode="async_h2d_int8",
            cross_bank=cross_bank,
            packed_int8=packed_int8,
            frontend_cache=frontend_cache,
            use_c1_cache=use_c1_cache,
            use_c2_vit_cache=use_c2_vit_cache,
            online_observer=obs,
            seed=seed,
        )

    dc_sum = dc_stats.summary()
    online_mac_spd = float(stats.get("theoretical_macs_speedup", 1.0))
    mac_nat = int(stats.get("theoretical_native_macs", 0) or 0)
    mac_meth_online = int(stats.get("theoretical_method_macs", 0) or 0)
    omitted_macs_val = int(omitted_n2_macs["val"])
    stats["online_only_macs_speedup"] = online_mac_spd
    stats["cachedit_stats"] = dc_sum
    stats["omitted_n2_macs"] = omitted_macs_val
    if mac_nat > 0 and mac_meth_online > 0:
        eff_mac_meth = max(1, mac_meth_online - omitted_macs_val)
        stats["theoretical_method_macs"] = int(eff_mac_meth)
        stats["theoretical_macs_speedup"] = float(mac_nat) / float(eff_mac_meth)
    else:
        db_mac_spd = float(dc_sum["effective_mac_speedup"])
        stats["theoretical_macs_speedup"] = float(online_mac_spd * db_mac_spd)
    return img, stats


def run_qwen_online_plus_teacache(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cross_bank: Any,
    sketch_banks: list[Any],
    cross_cfg: Any,
    teacache_thresh: float = 0.2,
    teacache_coeffs: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, ...] | None = None,
    frontend_cache: Any = None,
    use_c1_cache: bool = True,
    use_c2_vit_cache: bool = True,
    packed_int8: bool = True,
    num_steps: int = TOTAL_STEPS,
    branches: int | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Run orthogonal composition: Online-PerRef (spatial/ref KV reuse) + TeaCache (temporal step skip)."""
    from .qwen_runtime import build_qwen_schedule
    from .v2_helpers import make_gpu_observer

    dev = rt.pipe._execution_device
    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    sched = build_qwen_schedule("Native", len(images), steps=int(num_steps), branches=eff_branches)
    obs = make_gpu_observer(cross_cfg, sketch_banks, len(images), dev)
    cfg_enabled = eff_branches > 1

    eff_thresh = float(teacache_thresh if rel_l1_thresh is None else rel_l1_thresh)
    eff_coeffs = tuple(float(x) for x in (teacache_coeffs if coefficients is None else coefficients))
    force_steps = _build_qwen_online_force_steps(
        cross_cfg, int(num_steps), include_anchor_and_cross_start=True
    )

    def _active_sig() -> Any:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is None:
            return None
        return (
            ctx.schedule.fresh_refs_for_call(ctx.call),
            ctx.schedule.retired_refs_for_call(ctx.call),
            tuple((rk, kind) for rk, kind, _ in ctx.schedule.cached_refs_for_call(ctx.call, 0)),
        )

    omitted_n2_macs = {"val": 0}
    n_blocks_q = len(rt.model.transformer_blocks) if hasattr(rt.model, "transformer_blocks") else 0

    def _on_skip() -> None:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is not None and ctx.ring_buf is not None:
            ctx.ring_buf.release_call(ctx.call)
        if ctx is not None and ctx.group_sizes and n_blocks_q > 0:
            from .qwen_runtime import per_ref_qwen_call_macs

            fresh_refs = ctx.schedule.fresh_refs_for_call(ctx.call)
            retired_set = set(ctx.schedule.retired_refs_for_call(ctx.call))
            kv_refs = tuple(k for k in range(len(ctx.group_sizes) - 1) if k not in retired_set)
            n_txt = int(getattr(ctx, "n_text", 0) or 0)
            cm = per_ref_qwen_call_macs(
                rt.model, ctx.group_sizes, fresh_refs, n_txt, batch=1, active_kv_refs=kv_refs
            )
            omitted_n2_macs["val"] += int(n_blocks_q * int(cm["per_block_total"]))

    def _needs_within_capture() -> bool:
        ctx = getattr(rt, "_active_ctx", None)
        if ctx is None or ctx.call < 0:
            return False
        return bool(ctx.schedule.within_capture_refs_for_call(ctx.call))

    with install_qwen_teacache(
        rt.model,
        rel_l1_thresh=eff_thresh,
        coefficients=eff_coeffs,
        num_steps=int(num_steps),
        cfg=cfg_enabled,
    ) as tc_stats:
        tc_fwd = rt.model.forward
        local_calls = {"n": 0}
        last_sig_by_branch: dict[str, Any] = {}

        def _guarded_teacache_forward(*args: Any, **kwargs: Any):
            c_idx = local_calls["n"]
            local_calls["n"] += 1
            n_br = 2 if cfg_enabled else 1
            branch = f"b{c_idx % n_br}"
            ctx = getattr(rt, "_active_ctx", None)
            step_idx = (ctx.call // n_br) if (ctx is not None and ctx.call >= 0) else (c_idx // n_br)
            state = tc_stats.branches.get(branch)
            cur_sig = _active_sig()
            if state is not None and cur_sig is not None:
                prev_sig = last_sig_by_branch.get(branch)
                if prev_sig is not None and cur_sig != prev_sig:
                    state.prev_modulated_input = None
                    state.prev_residual = None
                    state.accumulated_rel_l1 = 0.0
                last_sig_by_branch[branch] = cur_sig
            if state is not None and (step_idx in force_steps or _needs_within_capture()):
                state.prev_residual = None
                state.accumulated_rel_l1 = 0.0
            prev_skipped = state.skipped_calls if state is not None else 0
            out = tc_fwd(*args, **kwargs)
            state_after = tc_stats.branches.get(branch)
            if state_after is not None and state_after.skipped_calls > prev_skipped:
                _on_skip()
            return out

        rt.model.forward = _guarded_teacache_forward
        try:
            img, _, stats = rt.generate(
                images,
                prompt,
                image_hashes=image_hashes,
                schedule=sched,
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
            rt.model.forward = tc_fwd

    tc_sum = tc_stats.summary()
    online_mac_spd = float(stats.get("theoretical_macs_speedup", 1.0))
    mac_nat = int(stats.get("theoretical_native_macs", 0) or 0)
    mac_meth_online = int(stats.get("theoretical_method_macs", 0) or 0)
    omitted_macs_val = int(omitted_n2_macs["val"])
    stats["online_only_macs_speedup"] = online_mac_spd
    stats["teacache_stats"] = tc_sum
    stats["omitted_n2_macs"] = omitted_macs_val
    if mac_nat > 0 and mac_meth_online > 0:
        eff_mac_meth = max(1, mac_meth_online - omitted_macs_val)
        stats["theoretical_method_macs"] = int(eff_mac_meth)
        stats["theoretical_macs_speedup"] = float(mac_nat) / float(eff_mac_meth)
    else:
        skip_r = float(tc_sum["skip_rate"])
        tc_mac_spd = (1.0 / max(1e-6, 1.0 - skip_r)) if skip_r > 0.0 else 1.0
        stats["theoretical_macs_speedup"] = float(online_mac_spd * tc_mac_spd)
    return img, stats


def run_flux2_toca(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    height: int,
    width: int,
    seed: int,
    cfg_spec: ToCaConfig,
) -> dict[str, Any]:
    """Run strictly naive pure-PyTorch ToCa (no C1, no Triton) on FLUX.2-klein-4B."""
    from .flux2_runtime import run_flux2_request

    with install_flux2_toca(pipe.transformer, cfg_spec=cfg_spec) as tc_stats:
        res = run_flux2_request(
            pipe,
            images=images,
            image_hashes=image_hashes,
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=cfg_spec.num_steps,
            seed=seed,
            use_c1_cache=False,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    res["toca_stats"] = tc_sum
    res["theoretical_macs_speedup"] = float(tc_sum["effective_mac_speedup"])
    return res


def run_qwen_toca(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str],
    prompt: str,
    seed: int,
    cfg_spec: ToCaConfig,
    num_steps: int | None = None,
    branches: int | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Run strictly naive pure-PyTorch ToCa (no C1+C2, no Triton) on Qwen-Image-Edit-2509."""
    from .qwen_runtime import build_qwen_schedule

    eff_steps = int(cfg_spec.num_steps) if num_steps is None else int(num_steps)
    eff_branches = (2 if rt.cfg > 1.0 else 1) if branches is None else int(branches)
    eff_cfg_spec = cfg_spec if int(cfg_spec.num_steps) == eff_steps else replace(cfg_spec, num_steps=eff_steps)
    sched = build_qwen_schedule("Native", len(images), steps=eff_steps, branches=eff_branches)
    cfg_enabled = eff_branches > 1
    with install_qwen_toca(rt.model, cfg_spec=eff_cfg_spec, cfg=cfg_enabled) as tc_stats:
        img, _, stats = rt.generate(
            images,
            prompt,
            image_hashes=image_hashes,
            schedule=sched,
            seed=seed,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
        )
    tc_sum = tc_stats.summary()
    stats["toca_stats"] = tc_sum
    stats["theoretical_macs_speedup"] = float(tc_sum["effective_mac_speedup"])
    return img, stats

