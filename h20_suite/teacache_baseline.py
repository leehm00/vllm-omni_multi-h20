# SPDX-License-Identifier: Apache-2.0
"""Standalone CFG-aware TeaCache baseline hooks for Qwen-Image-Edit-2509 and FLUX.2-klein-4B."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


QWEN_TEACACHE_COEFFS: tuple[float, ...] = (-450.0, 280.0, -45.0, 3.2, -0.02)
FLUX2_TEACACHE_COEFFS: tuple[float, ...] = (498.651651, -283.781631, 55.8554382, -3.82021401, 0.264230861)
LINEAR_TEACACHE_COEFFS: tuple[float, ...] = (1.0, 0.0)


@dataclass
class TeaCacheBranchState:
    cnt: int = 0
    accumulated_rel_l1: float = 0.0
    prev_modulated_input: torch.Tensor | None = None
    prev_residual: torch.Tensor | None = None
    skipped_calls: int = 0
    total_calls: int = 0
    rel_l1_trace: list[float] = field(default_factory=list)


@dataclass
class TeaCacheStats:
    model: str
    rel_l1_thresh: float
    branches: dict[str, TeaCacheBranchState] = field(default_factory=dict)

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

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "rel_l1_thresh": self.rel_l1_thresh,
            "total_calls": self.total_calls,
            "skipped_calls": self.skipped_calls,
            "skip_rate": self.skip_rate,
            "rel_l1_traces": {k: list(v.rel_l1_trace) for k, v in self.branches.items()},
        }


def _should_compute_teacache(
    state: TeaCacheBranchState,
    modulated_inp: torch.Tensor,
    *,
    rescale_fn: np.poly1d,
    rel_l1_thresh: float,
    total_steps: int | None = None,
) -> bool:
    idx = state.cnt
    state.total_calls += 1
    if idx == 0 or state.prev_modulated_input is None:
        state.accumulated_rel_l1 = 0.0
        return True
    if total_steps is not None and idx >= total_steps - 1:
        state.accumulated_rel_l1 = 0.0
        return True

    prev = state.prev_modulated_input
    if tuple(prev.shape) != tuple(modulated_inp.shape):
        state.accumulated_rel_l1 = 0.0
        return True

    denom = float(prev.abs().mean().clamp_min(1e-8).item())
    rel_dist = float((modulated_inp - prev).abs().mean().item()) / denom
    rescaled = abs(float(rescale_fn(rel_dist)))
    state.rel_l1_trace.append(rescaled)
    if rel_l1_thresh <= 0.0:
        state.accumulated_rel_l1 = 0.0
        return True
    state.accumulated_rel_l1 += rescaled
    if state.accumulated_rel_l1 < float(rel_l1_thresh) and state.prev_residual is not None:
        state.skipped_calls += 1
        return False
    state.accumulated_rel_l1 = 0.0
    return True


def _compute_text_seq_len_from_mask_compat(
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
) -> tuple[int, Any, torch.Tensor | None]:
    try:
        from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask

        return compute_text_seq_len_from_mask(encoder_hidden_states, encoder_hidden_states_mask)
    except Exception:
        return int(encoder_hidden_states.shape[1]), None, encoder_hidden_states_mask


@contextlib.contextmanager
def install_qwen_teacache(
    transformer: Any,
    *,
    rel_l1_thresh: float = 0.2,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    num_steps: int | None = 28,
    cfg: bool = True,
):
    """Attach CFG-aware TeaCache directly to ``QwenImageTransformer2DModel.forward``."""
    orig_forward = transformer.forward
    rescale_fn = np.poly1d(list(coefficients))
    stats = TeaCacheStats(model="qwen-2509", rel_l1_thresh=float(rel_l1_thresh))
    call_counter = {"n": 0}

    def teacache_forward(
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

        branch = f"b{call_counter['n'] % (2 if cfg else 1)}"
        call_counter["n"] += 1
        state = stats.branches.setdefault(branch, TeaCacheBranchState())

        hs = transformer.img_in(hidden_states)
        ts = timestep.to(hs.dtype)
        zero_cond_t = bool(getattr(transformer, "zero_cond_t", False))
        if zero_cond_t and img_shapes is not None:
            ts = torch.cat([ts, ts * 0], dim=0)
            modulate_index = torch.tensor(
                [[0] * int(np.prod(sample[0])) + [1] * sum(int(np.prod(s)) for s in sample[1:]) for sample in img_shapes],
                device=ts.device,
                dtype=torch.int,
            )
        else:
            modulate_index = None

        enc = transformer.txt_in(transformer.txt_norm(encoder_hidden_states))
        text_seq_len, _, enc_mask = _compute_text_seq_len_from_mask_compat(enc, encoder_hidden_states_mask)
        g_in = guidance.to(hs.dtype) * 1000 if guidance is not None else None
        temb = (
            transformer.time_text_embed(ts, hs, additional_t_cond)
            if g_in is None
            else transformer.time_text_embed(ts, g_in, hs, additional_t_cond)
        )

        block0 = transformer.transformer_blocks[0]
        img_mod1, _ = block0.img_mod(temb).chunk(2, dim=-1)
        modulated_inp, _ = block0._modulate(block0.img_norm1(hs), img_mod1, modulate_index)

        mod_cmp = modulated_inp
        if img_shapes and len(img_shapes[0]) > 1:
            n_noisy = int(np.prod(img_shapes[0][0]))
            if 0 < n_noisy < modulated_inp.shape[1]:
                mod_cmp = modulated_inp[:, :n_noisy]

        should_compute = _should_compute_teacache(
            state, mod_cmp, rescale_fn=rescale_fn, rel_l1_thresh=rel_l1_thresh, total_steps=num_steps
        )
        if not should_compute and state.prev_residual is not None and tuple(state.prev_residual.shape) == tuple(hs.shape):
            hs = hs + state.prev_residual
        else:
            image_rotary_emb = transformer.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hs.device)
            block_attn_kwargs = attention_kwargs.copy() if attention_kwargs is not None else {}
            if enc_mask is not None:
                bs, img_seq_len = hs.shape[:2]
                img_mask = torch.ones((bs, img_seq_len), dtype=torch.bool, device=hs.device)
                block_attn_kwargs["attention_mask"] = torch.cat([enc_mask, img_mask], dim=1)
            ori_hs = hs.clone()
            for idx_b, blk in enumerate(transformer.transformer_blocks):
                enc, hs = blk(
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    encoder_hidden_states_mask=None,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=block_attn_kwargs,
                    modulate_index=modulate_index,
                )
                if controlnet_block_samples is not None:
                    interval = int(np.ceil(len(transformer.transformer_blocks) / len(controlnet_block_samples)))
                    hs = hs + controlnet_block_samples[idx_b // interval]
            state.prev_residual = (hs - ori_hs).detach()

        state.prev_modulated_input = mod_cmp.detach()
        state.cnt += 1

        temb_out = temb.chunk(2, dim=0)[0] if zero_cond_t else temb
        hs = transformer.norm_out(hs, temb_out)
        output = transformer.proj_out(hs)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    transformer.forward = teacache_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_forward


def _extract_flux2_modulated_input(transformer: Any, hs: torch.Tensor, double_mod_img: torch.Tensor) -> torch.Tensor:
    blk0 = transformer.transformer_blocks[0]
    if hasattr(blk0, "norm1"):
        try:
            from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

            (shift_msa, scale_msa, _), _ = Flux2Modulation.split(double_mod_img, 2)
            return (1 + scale_msa) * blk0.norm1(hs) + shift_msa
        except Exception:
            pass
    return double_mod_img


@contextlib.contextmanager
def install_flux2_teacache(
    transformer: Any,
    *,
    rel_l1_thresh: float = 0.15,
    coefficients: tuple[float, ...] = LINEAR_TEACACHE_COEFFS,
    num_steps: int | None = 4,
):
    """Attach TeaCache directly to ``Flux2Transformer2DModel.forward``."""
    orig_forward = transformer.forward
    rescale_fn = np.poly1d(list(coefficients))
    stats = TeaCacheStats(model="flux2-klein-4b", rel_l1_thresh=float(rel_l1_thresh))

    def teacache_forward(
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

        state = stats.branches.setdefault("default", TeaCacheBranchState())
        num_txt_tokens = int(encoder_hidden_states.shape[1])

        ts = timestep.to(hidden_states.dtype) * 1000
        g_in = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
        temb = transformer.time_guidance_embed(ts, g_in)

        double_mod_img = transformer.double_stream_modulation_img(temb)
        double_mod_txt = transformer.double_stream_modulation_txt(temb)
        single_mod = transformer.single_stream_modulation(temb)

        hs = transformer.x_embedder(hidden_states)
        enc = transformer.context_embedder(encoder_hidden_states)
        modulated_inp = _extract_flux2_modulated_input(transformer, hs, double_mod_img)

        mod_cmp = modulated_inp
        if img_ids is not None:
            i_ids_cmp = img_ids[0] if img_ids.ndim == 3 else img_ids
            noisy_mask = i_ids_cmp[:, 0] == 0
            if 0 < int(noisy_mask.sum().item()) < modulated_inp.shape[1]:
                mod_cmp = modulated_inp[:, noisy_mask]

        should_compute = _should_compute_teacache(
            state, mod_cmp, rescale_fn=rescale_fn, rel_l1_thresh=rel_l1_thresh, total_steps=num_steps
        )
        if not should_compute and state.prev_residual is not None and tuple(state.prev_residual.shape) == tuple(hs.shape):
            hs = hs + state.prev_residual
        else:
            i_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
            t_ids = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
            img_rot = transformer.pos_embed(i_ids)
            txt_rot = transformer.pos_embed(t_ids)
            concat_rot = (
                torch.cat([txt_rot[0], img_rot[0]], dim=0),
                torch.cat([txt_rot[1], img_rot[1]], dim=0),
            )
            ori_hs = hs.clone()
            for blk in transformer.transformer_blocks:
                enc, hs = blk(
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    image_rotary_emb=concat_rot,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            joint = torch.cat([enc, hs], dim=1)
            for sblk in transformer.single_transformer_blocks:
                joint = sblk(
                    hidden_states=joint,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rot,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            hs = joint[:, num_txt_tokens:, ...]
            state.prev_residual = (hs - ori_hs).detach()

        state.prev_modulated_input = mod_cmp.detach()
        state.cnt += 1

        hs = transformer.norm_out(hs, temb)
        output = transformer.proj_out(hs)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    transformer.forward = teacache_forward
    try:
        yield stats
    finally:
        transformer.forward = orig_forward
