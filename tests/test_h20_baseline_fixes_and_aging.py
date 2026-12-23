# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for H20 baseline fixes, candidates, AVD cap, aging handoff, crossover, and safetensors."""

from __future__ import annotations

import inspect
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import einops
import pytest
import torch
import torch.nn as nn
from diffusers.models.modeling_outputs import Transformer2DModelOutput

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.env_paths import validate_safetensors_header
from h20_suite.h8_p0_gates import _compute_aging_crossover_curve, _summarize_aging_crossover
from h20_suite.naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaBranchState,
    ToCaConfig,
    ToCaStats,
    _toca_effective_ratio,
    install_flux2_cachedit,
    install_qwen_cachedit,
    run_qwen_naive_regione,
    suggest_cachedit_candidates,
)
from h20_suite.omnigen2_runtime import (
    build_aging_handoff_omnigen2_schedule,
    build_omnigen2_schedule,
    install_omnigen2_teacache,
    run_omnigen2_naive_regione,
)
from h20_suite.qwen_runtime import (
    PreRopeQwenKVBank,
    build_aging_handoff_qwen_schedule,
    build_qwen_schedule,
)
from h20_suite.teacache_baseline import install_flux2_teacache, install_qwen_teacache
from h20_suite.v2_helpers import suggest_teacache_candidates
from scripts.summarize_h20_v2 import summarize_v2_run_directory


# ---------------------------------------------------------------------------
# 1. ToCa warmup, effective ratio floor, dynamic saliency & seq_len MAC scaling
# ---------------------------------------------------------------------------


def test_toca_warmup_effective_ratio_and_dynamic_saliency() -> None:
    cfg4 = ToCaConfig(num_steps=4, num_layers=10)
    cfg8 = ToCaConfig(num_steps=8, num_layers=10)
    cfg28 = ToCaConfig(num_steps=28, num_layers=10)
    assert cfg4.effective_warmup_steps() == 1
    assert cfg8.effective_warmup_steps() == 2
    assert cfg28.effective_warmup_steps() == 4

    cfg_override = ToCaConfig(num_steps=8, num_layers=10, warmup_steps=5)
    assert cfg_override.effective_warmup_steps() == 5
    cfg_clamped = ToCaConfig(num_steps=4, num_layers=10, warmup_steps=10)
    assert cfg_clamped.effective_warmup_steps() == 3

    d = cfg_override.to_dict()
    assert "warmup_steps" in d
    assert d["warmup_steps"] == 5

    cfg_ddim = ToCaConfig(num_steps=28, num_layers=60, fresh_ratio=0.20, ratio_scheduler="ToCa-ddim50")
    for step in range(28):
        for layer in (0, 29, 59):
            for mod in ("attn", "mlp"):
                r = _toca_effective_ratio(cfg_ddim, step=step, layer=layer, module=mod)  # type: ignore[arg-type]
                assert r > 0.0, f"step={step}, layer={layer}, mod={mod} gave {r}"
                assert r >= 0.05, f"step={step}, layer={layer}, mod={mod} below 0.05 floor: {r}"
                if step >= 21:
                    assert r >= 0.05

    cfg_zero = ToCaConfig(num_steps=28, num_layers=60, fresh_ratio=0.0, ratio_scheduler="ToCa-ddim50")
    assert _toca_effective_ratio(cfg_zero, step=25, layer=0, module="attn") == 0.0

    # Dynamic saliency in ToCaBranchState.select_fresh
    state = ToCaBranchState()
    prev = torch.ones((1, 16, 8), dtype=torch.float32)
    state.prev_tokens_cache[0] = prev.clone()
    tokens = prev.clone()
    high_delta_ids = [1, 6, 11]
    for idx in high_delta_ids:
        tokens[0, idx, :] = 11.0  # large delta relative to static tokens

    cfg_sel = ToCaConfig(
        num_steps=28,
        num_layers=10,
        fresh_ratio=0.19,  # 0.19 * 16 = 3.04 -> k_fresh=3 at step where eff_ratio ~ 0.19..0.25
        ratio_scheduler="constant",
        soft_fresh_weight=0.25,
        spatial_bonus_ratio=0.0,
    )
    fresh_idx, realized = state.select_fresh(tokens, cfg=cfg_sel, step=5, layer_idx=0, grid_shapes=[(4, 4)])
    assert fresh_idx.shape == (1, 3)
    assert math.isclose(realized, 3.0 / 16.0, rel_tol=1e-6)
    assert set(fresh_idx[0].tolist()) == set(high_delta_ids)
    # Updated prev_tokens_cache[0] at selected fresh rows
    assert torch.allclose(state.prev_tokens_cache[0][:, fresh_idx[0]], tokens[:, fresh_idx[0]])

    # Also verify non-zero spatial_bonus_ratio still ranks high-delta tokens at top
    state_bon = ToCaBranchState()
    state_bon.prev_tokens_cache[0] = prev.clone()
    cfg_bon = ToCaConfig(
        num_steps=28,
        num_layers=10,
        fresh_ratio=0.19,
        ratio_scheduler="constant",
        soft_fresh_weight=0.25,
        spatial_bonus_ratio=0.6,
        spatial_grid_size=2,
    )
    fresh_idx_bon, _ = state_bon.select_fresh(tokens, cfg=cfg_bon, step=5, layer_idx=0, grid_shapes=[(4, 4)])
    assert set(fresh_idx_bon[0].tolist()) == set(high_delta_ids)

    # ToCaStats.record_block_dims: effective_mac_speedup scales with seq_len (not hardcoded 0.55)
    stats_short = ToCaStats(model="qwen-2509", config=cfg28, full_steps=4, toca_steps=24, fresh_ratios_realized=[0.25] * 24)
    stats_long = ToCaStats(model="qwen-2509", config=cfg28, full_steps=4, toca_steps=24, fresh_ratios_realized=[0.25] * 24)
    stats_short.record_block_dims(seq_len=256, hidden_dim=3072)
    stats_long.record_block_dims(seq_len=8192, hidden_dim=3072)
    assert stats_long.ffn_flop_fracs[0] < stats_short.ffn_flop_fracs[0]
    assert not math.isclose(stats_short.ffn_flop_fracs[0], 0.55, abs_tol=1e-4)
    assert stats_long.effective_mac_speedup > stats_short.effective_mac_speedup


# ---------------------------------------------------------------------------
# 2. TeaCache & Cache-DiT noisy-only invariance across K=1 vs K=3 static refs
# ---------------------------------------------------------------------------


class _MockQwenBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim)
        self.img_mod = nn.Linear(dim, 6 * dim)
        self.mlp = nn.Linear(dim, dim)

    def _modulate(
        self, x: torch.Tensor, mod_params: torch.Tensor, index: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        if index is not None:
            b = shift.size(0) // 2
            s0, s1 = shift[:b].unsqueeze(1), shift[b:].unsqueeze(1)
            sc0, sc1 = scale[:b].unsqueeze(1), scale[b:].unsqueeze(1)
            g0, g1 = gate[:b].unsqueeze(1), gate[b:].unsqueeze(1)
            shift = torch.where(index.unsqueeze(-1) == 0, s0, s1)
            scale = torch.where(index.unsqueeze(-1) == 0, sc0, sc1)
            gate = torch.where(index.unsqueeze(-1) == 0, g0, g1)
        else:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
            gate = gate.unsqueeze(1)
        return x * (1.0 + scale) + shift, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: Any = None,
        modulate_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del encoder_hidden_states_mask, image_rotary_emb, joint_attention_kwargs
        img_mod1, _ = self.img_mod(temb).chunk(2, dim=-1)
        mod_x, gate = self._modulate(self.img_norm1(hidden_states), img_mod1, modulate_index)
        hs_out = hidden_states + 0.1 * gate * torch.tanh(self.mlp(mod_x))
        return encoder_hidden_states, hs_out


class _MockQwenTransformer(nn.Module):
    def __init__(self, dim: int = 16, n_blocks: int = 3) -> None:
        super().__init__()
        self.zero_cond_t = True
        self.img_in = nn.Linear(dim, dim)
        self.txt_norm = nn.LayerNorm(dim)
        self.txt_in = nn.Linear(dim, dim)
        self.t_proj = nn.Linear(1, dim)
        self.transformer_blocks = nn.ModuleList([_MockQwenBlock(dim) for _ in range(n_blocks)])
        self.proj_out = nn.Linear(dim, dim)

    def time_text_embed(self, ts: torch.Tensor, hs: torch.Tensor, additional_t_cond: Any = None) -> torch.Tensor:
        del hs, additional_t_cond
        return torch.sin(self.t_proj(ts.unsqueeze(-1)))

    def pos_embed(self, img_shapes: Any, max_txt_seq_len: int = 0, device: Any = None) -> tuple[None, None]:
        del img_shapes, max_txt_seq_len, device
        return (None, None)

    def norm_out(self, hs: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        del temb
        return hs

    def forward(self, *args: Any, **kwargs: Any) -> Transformer2DModelOutput:
        raise NotImplementedError("Expected hook to replace forward")


class _MockFlux2DualBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor,
        temb_mod_txt: Any = None,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del temb_mod_txt, image_rotary_emb, joint_attention_kwargs
        scale = temb_mod_img[:, : hidden_states.shape[-1]].unsqueeze(1)
        hs_out = hidden_states + 0.1 * torch.tanh(self.mlp(self.norm1(hidden_states) * (1.0 + scale)))
        return encoder_hidden_states, hs_out


class _MockFlux2SingleBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Any = None,
        temb_mod: Any = None,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: Any = None,
    ) -> torch.Tensor:
        del encoder_hidden_states, temb_mod, image_rotary_emb, joint_attention_kwargs
        return hidden_states + 0.05 * torch.tanh(self.mlp(hidden_states))


class _MockFlux2Transformer(nn.Module):
    def __init__(self, dim: int = 16, n_dual: int = 2, n_single: int = 2) -> None:
        super().__init__()
        self.x_embedder = nn.Linear(dim, dim)
        self.context_embedder = nn.Linear(dim, dim)
        self.t_proj = nn.Linear(1, dim)
        self.double_img_mod = nn.Linear(dim, 6 * dim)
        self.transformer_blocks = nn.ModuleList([_MockFlux2DualBlock(dim) for _ in range(n_dual)])
        self.single_transformer_blocks = nn.ModuleList([_MockFlux2SingleBlock(dim) for _ in range(n_single)])
        self.proj_out = nn.Linear(dim, dim)

    def time_guidance_embed(self, ts: torch.Tensor, g_in: Any = None) -> torch.Tensor:
        del g_in
        return torch.sin(self.t_proj(ts.unsqueeze(-1)))

    def double_stream_modulation_img(self, temb: torch.Tensor) -> torch.Tensor:
        return self.double_img_mod(temb)

    def double_stream_modulation_txt(self, temb: torch.Tensor) -> torch.Tensor:
        return temb

    def single_stream_modulation(self, temb: torch.Tensor) -> torch.Tensor:
        return temb

    def pos_embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(ids.shape[0])
        return torch.zeros((n, 4)), torch.zeros((n, 4))

    def norm_out(self, hs: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        del temb
        return hs

    def forward(self, *args: Any, **kwargs: Any) -> Transformer2DModelOutput:
        raise NotImplementedError("Expected hook to replace forward")


class _MockOmniGen2Layer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.modulation = True
        self.ln = nn.LayerNorm(dim)
        self.mod_proj = nn.Linear(dim, 2 * dim)
        self.mlp = nn.Linear(dim, dim)

    def norm1(self, x: torch.Tensor, temb: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        shift, scale = self.mod_proj(temb).chunk(2, dim=-1)
        out = self.ln(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return out, None, None, None

    def forward(self, hs: torch.Tensor, attn_mask: Any, full_rot: Any, temb: torch.Tensor) -> torch.Tensor:
        del attn_mask, full_rot
        mod_x, _, _, _ = self.norm1(hs, temb)
        return hs + 0.1 * torch.tanh(self.mlp(mod_x))


class _MockOmniGen2Transformer(nn.Module):
    def __init__(self, dim: int = 16, patch_size: int = 2, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=dim, patch_size=patch_size)
        self.t_proj = nn.Linear(1, dim)
        self.txt_proj = nn.Linear(dim, dim)
        self.patch_proj = nn.Linear(dim, dim)
        self.context_refiner = nn.ModuleList()
        self.layers = nn.ModuleList([_MockOmniGen2Layer(dim) for _ in range(n_layers)])

    def time_caption_embed(
        self, timestep: torch.Tensor, text_hidden_states: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temb = torch.sin(self.t_proj(timestep.to(dtype).unsqueeze(-1)))
        txt_emb = self.txt_proj(text_hidden_states.to(dtype))
        return temb, txt_emb

    def flat_and_pad_to_seq(
        self, hs_list: list[torch.Tensor], ref_image_hidden_states: list[list[torch.Tensor]] | None
    ) -> tuple[Any, ...]:
        p = int(self.config.patch_size)
        noi_patches = [einops.rearrange(h, "c (h p1) (w p2) -> (h w) (p1 p2 c)", p1=p, p2=p) for h in hs_list]
        pad_hs = torch.stack(noi_patches, dim=0)
        l_eff_img_len = [int(x.shape[0]) for x in noi_patches]
        img_sizes = [(int(h.shape[1]), int(h.shape[2])) for h in hs_list]
        ref_patches_all: list[torch.Tensor] = []
        l_eff_ref_len: list[int] = []
        ref_img_sizes: list[list[tuple[int, int]]] = []
        if ref_image_hidden_states:
            for refs_for_b in ref_image_hidden_states:
                r_toks = [einops.rearrange(r, "c (h p1) (w p2) -> (h w) (p1 p2 c)", p1=p, p2=p) for r in refs_for_b]
                cat_r = torch.cat(r_toks, dim=0)
                ref_patches_all.append(cat_r)
                l_eff_ref_len.append(int(cat_r.shape[0]))
                ref_img_sizes.append([(int(r.shape[1]), int(r.shape[2])) for r in refs_for_b])
            pad_ref_hs = torch.stack(ref_patches_all, dim=0)
        else:
            pad_ref_hs = pad_hs.new_zeros((len(hs_list), 0, pad_hs.shape[-1]))
            l_eff_ref_len = [0] * len(hs_list)
        return pad_hs, pad_ref_hs, None, None, l_eff_ref_len, l_eff_img_len, ref_img_sizes, img_sizes

    def rope_embedder(
        self,
        freqs_cis: Any,
        text_attention_mask: torch.Tensor,
        l_eff_ref_len: list[int],
        l_eff_img_len: list[int],
        ref_img_sizes: Any,
        img_sizes: Any,
        device: Any,
    ) -> tuple[Any, ...]:
        del freqs_cis, ref_img_sizes, img_sizes, device
        enc_seq_lens = [int(text_attention_mask.shape[1])] * len(l_eff_img_len)
        seq_lens = [e + r + i for e, r, i in zip(enc_seq_lens, l_eff_ref_len, l_eff_img_len)]
        return None, None, None, None, enc_seq_lens, seq_lens

    def img_patch_embed_and_refine(
        self,
        pad_hs: torch.Tensor,
        pad_ref_hs: torch.Tensor,
        img_mask: Any,
        ref_img_mask: Any,
        noi_rot: Any,
        ref_rot: Any,
        l_eff_ref_len: list[int],
        l_eff_img_len: list[int],
        temb: torch.Tensor,
    ) -> torch.Tensor:
        del img_mask, ref_img_mask, noi_rot, ref_rot, l_eff_ref_len, l_eff_img_len, temb
        img_tok = self.patch_proj(pad_hs)
        if pad_ref_hs.shape[1] > 0:
            ref_tok = self.patch_proj(pad_ref_hs)
            return torch.cat([ref_tok, img_tok], dim=1)
        return img_tok

    def norm_out(self, joint_hs: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        del temb
        return joint_hs

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Expected hook to replace forward")


@torch.no_grad()
def test_teacache_and_cachedit_noisy_only_invariance() -> None:
    torch.manual_seed(42)
    dim = 16
    n_steps = 6
    n_noisy = 4
    n_txt = 3

    # --- Qwen TeaCache & Cache-DiT ---
    qwen_model = _MockQwenTransformer(dim=dim, n_blocks=3).eval()
    noisy_seq = [torch.randn((1, n_noisy, dim)) for _ in range(n_steps)]
    static_ref_1 = torch.ones((1, 4, dim)) * 0.75
    static_ref_3 = torch.ones((1, 12, dim)) * 0.75
    enc_hs = torch.randn((1, n_txt, dim))
    enc_mask = torch.ones((1, n_txt), dtype=torch.bool)
    shapes_k1 = [[(1, 2, 2), (1, 2, 2)]]
    shapes_k3 = [[(1, 2, 2), (1, 2, 2), (1, 2, 2), (1, 2, 2)]]

    qwen_tc_traces: list[list[float]] = []
    for k_ref, ref_t, shp in ((1, static_ref_1, shapes_k1), (3, static_ref_3, shapes_k3)):
        with install_qwen_teacache(qwen_model, rel_l1_thresh=0.0, num_steps=n_steps, cfg=False) as tc_stats:
            for s in range(n_steps):
                hs_in = torch.cat([noisy_seq[s], ref_t], dim=1)
                _ = qwen_model(
                    hidden_states=hs_in,
                    encoder_hidden_states=enc_hs,
                    encoder_hidden_states_mask=enc_mask,
                    timestep=torch.tensor([float(n_steps - s) / n_steps]),
                    img_shapes=shp,
                )
        qwen_tc_traces.append(tc_stats.branches["b0"].rel_l1_trace)
    assert len(qwen_tc_traces[0]) == n_steps - 2
    for a, b in zip(qwen_tc_traces[0], qwen_tc_traces[1]):
        assert abs(a - b) < 1e-5

    qwen_cd_traces: list[list[float]] = []
    cd_cfg = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=3, residual_diff_threshold=0.0)
    for ref_t, shp in ((static_ref_1, shapes_k1), (static_ref_3, shapes_k3)):
        with install_qwen_cachedit(qwen_model, cfg_spec=cd_cfg, num_steps=n_steps, cfg=False) as cd_stats:
            for s in range(n_steps):
                hs_in = torch.cat([noisy_seq[s], ref_t], dim=1)
                _ = qwen_model(
                    hidden_states=hs_in,
                    encoder_hidden_states=enc_hs,
                    encoder_hidden_states_mask=enc_mask,
                    timestep=torch.tensor([float(n_steps - s) / n_steps]),
                    img_shapes=shp,
                )
        qwen_cd_traces.append(cd_stats.branches["b0"].rel_l1_trace)
    assert len(qwen_cd_traces[0]) == n_steps - 2
    for a, b in zip(qwen_cd_traces[0], qwen_cd_traces[1]):
        assert abs(a - b) < 1e-5

    # --- FLUX.2 TeaCache & Cache-DiT ---
    flux_model = _MockFlux2Transformer(dim=dim, n_dual=2, n_single=2).eval()
    txt_ids = torch.zeros((n_txt, 4))
    flux_ref_1 = torch.ones((1, 4, dim)) * 0.5
    flux_ref_3 = torch.ones((1, 12, dim)) * 0.5
    i_ids_k1 = torch.cat([torch.zeros((n_noisy, 4)), torch.ones((4, 4))], dim=0)
    i_ids_k3 = torch.cat(
        [
            torch.zeros((n_noisy, 4)),
            torch.ones((4, 4)),
            torch.full((4, 4), 2.0),
            torch.full((4, 4), 3.0),
        ],
        dim=0,
    )

    flux_tc_traces: list[list[float]] = []
    for ref_t, i_ids in ((flux_ref_1, i_ids_k1), (flux_ref_3, i_ids_k3)):
        with install_flux2_teacache(flux_model, rel_l1_thresh=0.0, num_steps=n_steps) as tc_stats:
            for s in range(n_steps):
                hs_in = torch.cat([noisy_seq[s], ref_t], dim=1)
                _ = flux_model(
                    hidden_states=hs_in,
                    encoder_hidden_states=enc_hs,
                    timestep=torch.tensor([float(n_steps - s) / n_steps]),
                    img_ids=i_ids,
                    txt_ids=txt_ids,
                )
        flux_tc_traces.append(tc_stats.branches["default"].rel_l1_trace)
    assert len(flux_tc_traces[0]) == n_steps - 2
    for a, b in zip(flux_tc_traces[0], flux_tc_traces[1]):
        assert abs(a - b) < 1e-5

    flux_cd_traces: list[list[float]] = []
    for ref_t, i_ids in ((flux_ref_1, i_ids_k1), (flux_ref_3, i_ids_k3)):
        with install_flux2_cachedit(flux_model, cfg_spec=cd_cfg, num_steps=n_steps) as cd_stats:
            for s in range(n_steps):
                hs_in = torch.cat([noisy_seq[s], ref_t], dim=1)
                _ = flux_model(
                    hidden_states=hs_in,
                    encoder_hidden_states=enc_hs,
                    timestep=torch.tensor([float(n_steps - s) / n_steps]),
                    img_ids=i_ids,
                    txt_ids=txt_ids,
                )
        flux_cd_traces.append(cd_stats.branches["default"].rel_l1_trace)
    assert len(flux_cd_traces[0]) == n_steps - 2
    for a, b in zip(flux_cd_traces[0], flux_cd_traces[1]):
        assert abs(a - b) < 1e-5

    # --- OmniGen2 TeaCache (l_eff_img_len tail slicing) ---
    # patch_size=2, hidden_size=16 => C = 16 / (2*2) = 4, H=4, W=4 -> 4 noisy tokens
    og2_model = _MockOmniGen2Transformer(dim=dim, patch_size=2, n_layers=2).eval()
    tr_mod = SimpleNamespace(rearrange=einops.rearrange, Transformer2DModelOutput=Transformer2DModelOutput)
    og2_noisy = [torch.randn((1, 4, 4, 4)) for _ in range(n_steps)]
    og2_ref_one = torch.ones((4, 2, 2)) * 0.6
    og2_txt = torch.randn((1, n_txt, dim))
    og2_mask = torch.ones((1, n_txt), dtype=torch.bool)
    og2_tc_traces: list[list[float]] = []
    for k_ref in (1, 3):
        refs = [[og2_ref_one.clone() for _ in range(k_ref)]]
        with install_omnigen2_teacache(
            og2_model, tr_mod, rel_l1_thresh=0.0, num_steps=n_steps, branches_per_step=1
        ) as tc_stats:
            for s in range(n_steps):
                _ = og2_model(
                    hidden_states=og2_noisy[s],
                    timestep=torch.tensor([float(n_steps - s) / n_steps]),
                    text_hidden_states=og2_txt,
                    freqs_cis=[],
                    text_attention_mask=og2_mask,
                    ref_image_hidden_states=refs,
                )
        og2_tc_traces.append(tc_stats.branches["b0"].rel_l1_trace)
    assert len(og2_tc_traces[0]) == n_steps - 2
    for a, b in zip(og2_tc_traces[0], og2_tc_traces[1]):
        assert abs(a - b) < 1e-5


# ---------------------------------------------------------------------------
# 3. Dense TeaCache and Cache-DiT candidate grids & fallbacks
# ---------------------------------------------------------------------------


def _assert_strictly_increasing(vals: list[float], *, min_gap: float | None = None) -> None:
    for i in range(1, len(vals)):
        diff = vals[i] - vals[i - 1]
        assert diff > 0.0, f"Not strictly increasing at index {i}: {vals}"
        if min_gap is not None:
            assert round(diff, 6) >= round(min_gap, 6), f"Gap {diff} < {min_gap} in {vals}"


def test_dense_teacache_and_cachedit_candidates() -> None:
    sample_traces = [[0.01 * i for i in range(1, 25)], [0.015 * i for i in range(1, 25)]]

    tc_28 = suggest_teacache_candidates(sample_traces, is_flux2=False, is_few_step=False)
    assert len(tc_28) == 8
    _assert_strictly_increasing(tc_28, min_gap=0.004)
    assert tc_28[0] < 0.05  # covers low quantile

    tc_few = suggest_teacache_candidates(sample_traces, is_flux2=False, is_few_step=True)
    assert len(tc_few) == 7
    _assert_strictly_increasing(tc_few, min_gap=0.004)

    tc_flux = suggest_teacache_candidates(sample_traces, is_flux2=True, is_few_step=False)
    assert len(tc_flux) == 6
    _assert_strictly_increasing(tc_flux, min_gap=0.004)

    # Empty trace fallbacks
    tc_empty_28 = suggest_teacache_candidates([], is_flux2=False, is_few_step=False)
    tc_empty_few = suggest_teacache_candidates([], is_flux2=False, is_few_step=True)
    tc_empty_flux = suggest_teacache_candidates([], is_flux2=True, is_few_step=False)
    assert len(tc_empty_28) == 8 and len(tc_empty_few) == 7 and len(tc_empty_flux) == 6
    _assert_strictly_increasing(tc_empty_28)
    _assert_strictly_increasing(tc_empty_few)
    _assert_strictly_increasing(tc_empty_flux)

    cd_nonflux = suggest_cachedit_candidates(sample_traces, is_flux2=False)
    assert len(cd_nonflux) == 7
    _assert_strictly_increasing(cd_nonflux, min_gap=0.004)

    cd_flux = suggest_cachedit_candidates(sample_traces, is_flux2=True)
    assert len(cd_flux) == 6
    _assert_strictly_increasing(cd_flux, min_gap=0.004)

    cd_empty_nonflux = suggest_cachedit_candidates([], is_flux2=False)
    cd_empty_flux = suggest_cachedit_candidates([], is_flux2=True)
    assert len(cd_empty_nonflux) == 7 and len(cd_empty_flux) == 6
    _assert_strictly_increasing(cd_empty_nonflux)
    _assert_strictly_increasing(cd_empty_flux)


# ---------------------------------------------------------------------------
# 4. RegionE max_consecutive_avd_skips config & gating logic
# ---------------------------------------------------------------------------


def _simulate_regione_avd_gate(ratios: list[float], *, max_consecutive_avd_skips: int, cache_threshold: float = 0.03) -> list[bool]:
    """Mirror the exact AVD skip/reset state machine in run_qwen_naive_regione / run_omnigen2_naive_regione."""
    consec_avd_skips = 0
    avd_accum = 1.0
    computed_flags: list[bool] = []
    for ratio in ratios:
        compute_step = True
        if consec_avd_skips < int(max_consecutive_avd_skips) and ratio < 1.0:
            cand_acc = avd_accum * ratio
            if (1.0 - cand_acc) <= cache_threshold:
                avd_accum = cand_acc
                compute_step = False
            else:
                avd_accum = 1.0
        else:
            avd_accum = 1.0

        if not compute_step:
            consec_avd_skips += 1
        else:
            consec_avd_skips = 0
        computed_flags.append(compute_step)
    return computed_flags


def test_regione_max_consecutive_avd_skips_config() -> None:
    cfg_default = RegionEConfig()
    assert cfg_default.max_consecutive_avd_skips == 2
    assert cfg_default.to_dict()["max_consecutive_avd_skips"] == 2

    cfg_override = RegionEConfig(max_consecutive_avd_skips=4)
    assert cfg_override.max_consecutive_avd_skips == 4
    assert cfg_override.to_dict()["max_consecutive_avd_skips"] == 4

    qwen_src = inspect.getsource(run_qwen_naive_regione)
    og2_src = inspect.getsource(run_omnigen2_naive_regione)
    for src in (qwen_src, og2_src):
        assert "max_consecutive_avd_skips" in src
        assert "consec_avd_skips" in src
        assert "consec_avd_skips < int(" in src

    # Logic test matching exact AVD loop: even with tiny error (ratio=0.999), cap forces compute every N+1 steps
    ratios = [0.999] * 7
    comp_cap2 = _simulate_regione_avd_gate(ratios, max_consecutive_avd_skips=2)
    assert comp_cap2 == [False, False, True, False, False, True, False]

    comp_cap1 = _simulate_regione_avd_gate(ratios, max_consecutive_avd_skips=1)
    assert comp_cap1 == [False, True, False, True, False, True, False]

    comp_cap0 = _simulate_regione_avd_gate(ratios, max_consecutive_avd_skips=0)
    assert comp_cap0 == [True] * 7


# ---------------------------------------------------------------------------
# 5. Aging handoff schedules (Qwen & OmniGen2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,baseline_builder,start_step,within_anchor,steps,branches",
    [
        (build_aging_handoff_qwen_schedule, build_qwen_schedule, 15, 14, 28, 2),
        (build_aging_handoff_omnigen2_schedule, build_omnigen2_schedule, 14, 13, 28, 2),
    ],
)
def test_aging_handoff_schedules_qwen_and_omnigen2(
    builder: Any,
    baseline_builder: Any,
    start_step: int,
    within_anchor: int,
    steps: int,
    branches: int,
) -> None:
    n_refs = 2

    # h=0 matches pure Cross on [start_step, steps)
    sched_h0 = builder(
        "h0",
        n_refs,
        start_step=start_step,
        within_anchor_step=within_anchor,
        handoff_age_by_ref=(0, 0),
        steps=steps,
        branches=branches,
    )
    pure_cross = baseline_builder("Cross-SameStep-Late50", n_refs, steps=steps, branches=branches)
    assert sched_h0.actions == pure_cross.actions
    assert sched_h0.origins == pure_cross.origins
    assert sched_h0.bank_source == "same_asset"
    expected_cross_calls = tuple(s * branches + b for s in range(start_step, steps) for b in range(branches))
    assert sched_h0.cross_calls_needed() == expected_cross_calls

    # h=steps matches pure Within on [start_step, steps)
    sched_hmax = builder(
        "hmax",
        n_refs,
        start_step=start_step,
        within_anchor_step=within_anchor,
        handoff_age_by_ref=(steps, steps),
        steps=steps,
        branches=branches,
    )
    pure_within = baseline_builder("Within-Late50", n_refs, steps=steps, branches=branches)
    assert sched_hmax.actions == pure_within.actions
    assert sched_hmax.origins == pure_within.origins
    assert sched_hmax.cross_calls_needed() == ()
    assert sched_hmax.bank_source == "none"

    # Intermediate h=4: within for age 1..4, cross for age >= 5
    sched_h4 = builder(
        "h4",
        n_refs,
        start_step=start_step,
        within_anchor_step=within_anchor,
        handoff_age_by_ref=(4, 4),
        steps=steps,
        branches=branches,
    )
    assert sched_h4.bank_source == "same_asset"
    assert len(sched_h4.cross_calls_needed()) < len(sched_h0.cross_calls_needed())
    for s in range(start_step, steps):
        age = s - within_anchor
        for b in range(branches):
            for k in range(n_refs):
                if age <= 4:
                    assert sched_h4.actions[s][b][k] == "within"
                    assert sched_h4.origins[s][b][k] == within_anchor
                else:
                    assert sched_h4.actions[s][b][k] == "cross"
                    assert sched_h4.origins[s][b][k] == s
    for b in range(branches):
        assert sched_h4.within_capture_refs_for_call(within_anchor * branches + b) == (0, 1)

    # refresh_steps=(20,) keeps step 20 fresh, resets age so 21..24 are within (origin=20), 25+ are cross
    sched_ref = builder(
        "h4_ref20",
        n_refs,
        start_step=start_step,
        within_anchor_step=within_anchor,
        handoff_age_by_ref=(4, 4),
        refresh_steps=(20,),
        steps=steps,
        branches=branches,
    )
    for b in range(branches):
        for k in range(n_refs):
            assert sched_ref.actions[20][b][k] == "fresh"
            assert sched_ref.origins[20][b][k] is None
        assert sched_ref.within_capture_refs_for_call(within_anchor * branches + b) == (0, 1)
        assert sched_ref.within_capture_refs_for_call(20 * branches + b) == (0, 1)
    for s in range(21, 25):
        for b in range(branches):
            for k in range(n_refs):
                assert sched_ref.actions[s][b][k] == "within"
                assert sched_ref.origins[s][b][k] == 20
    for s in range(25, steps):
        for b in range(branches):
            for k in range(n_refs):
                assert sched_ref.actions[s][b][k] == "cross"
                assert sched_ref.origins[s][b][k] == s

    # Validation errors
    with pytest.raises(ValueError):
        builder("bad_len", n_refs, handoff_age_by_ref=(4,))
    with pytest.raises(ValueError):
        builder("bad_stride", n_refs, handoff_age_by_ref=(4, 4), anchor_step_stride=0)


# ---------------------------------------------------------------------------
# 6. Aging crossover curve, summary aggregation, and P0_GATE_REPORT rendering
# ---------------------------------------------------------------------------


def test_aging_crossover_curve_and_report_rendering(tmp_path: Path) -> None:
    branches = 2
    within_anchor_step = 14
    std_start_step = 15
    mid_refresh_step = 18
    n_steps = 21

    probe_r0 = PreRopeQwenKVBank(payload_dtype="bf16", keep_on_device=True)
    probe_r1 = PreRopeQwenKVBank(payload_dtype="bf16", keep_on_device=True)

    # Construct unit-radius (r=10) rotations so delta_t(age) grows monotonically with age
    # while delta_c(step) is strictly constant across every step:
    #   theta(age) = 0.12 * age => delta_t(age) = 2 * sin(0.06 * age)
    #     age=1: 0.1199, age=2: 0.2394, age=3: 0.3581, age=4: 0.4754, ...
    #   phi = 0.30 => delta_c = 2 * sin(0.15) = 0.29888 (constant)
    # Crossover happens exactly at age=3; after mid_refresh_step=18, age resets and within wins again!
    k_anc = torch.tensor([[[10.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    probe_r1.entries[(within_anchor_step * branches, 0, 0)] = (k_anc, k_anc)

    phi = 0.30
    for s in range(std_start_step, n_steps):
        age = s - within_anchor_step
        theta = 0.12 * age
        k1 = torch.tensor([[[10.0 * math.cos(theta), 10.0 * math.sin(theta), 0.0, 0.0]]], dtype=torch.float32)
        k0 = torch.tensor(
            [[[10.0 * math.cos(theta) * math.cos(phi), 10.0 * math.sin(theta) * math.cos(phi), 10.0 * math.sin(phi), 0.0]]],
            dtype=torch.float32,
        )
        probe_r1.entries[(s * branches, 0, 0)] = (k1, k1)
        probe_r0.entries[(s * branches, 0, 0)] = (k0, k0)

    aging_rows, per_ref_co = _compute_aging_crossover_curve(
        probe_r0,
        probe_r1,
        case_id="case_0",
        n_refs=1,
        probe_layers=(0,),
        branches=branches,
        within_anchor_step=within_anchor_step,
        std_start_step=std_start_step,
        n_steps=n_steps,
        mid_refresh_step=mid_refresh_step,
    )
    assert per_ref_co == {0: 3}
    by_step = {int(r["step"]): r for r in aging_rows}
    assert by_step[15]["cross_beats_within_k"] is False  # age 1
    assert by_step[16]["cross_beats_within_k"] is False  # age 2
    assert by_step[17]["cross_beats_within_k"] is True   # age 3
    assert by_step[19]["post_refresh_age"] == 1
    assert by_step[19]["post_refresh_within_wins_k"] is True

    handoff_rows = [
        {
            "case_id": "case_0",
            "arm": "Handoff-h0",
            "lpips": 0.0410,
            "mac_speedup": 1.35,
            "e2e_speedup": 1.25,
            "cross_calls_needed": 26,
            "cross_ram_saving_pct": 0.0,
        },
        {
            "case_id": "case_0",
            "arm": "Handoff-h3",
            "lpips": 0.0320,
            "mac_speedup": 1.35,
            "e2e_speedup": 1.28,
            "cross_calls_needed": 20,
            "cross_ram_saving_pct": 23.1,
        },
    ]
    aging_summary = _summarize_aging_crossover(aging_rows, handoff_rows)
    assert len(aging_summary["by_age"]) == n_steps - std_start_step
    assert [x["post_refresh_age"] for x in aging_summary["post_refresh_by_age"]] == [1, 2]
    cs = aging_summary["crossover_stats"]
    assert cs["n_ref_cases"] == 1
    assert cs["pct_within_wins_at_age1"] == 100.0
    assert cs["pct_cross_already_wins_at_age1"] == 0.0
    assert cs["pct_eventually_crosses_to_cross"] == 100.0
    assert cs["median_crossover_age"] == 3.0
    assert [a["arm"] for a in aging_summary["handoff_by_arm"]] == ["Handoff-h0", "Handoff-h3"]

    shard_dir = tmp_path / "H8Q_p0_mech_oracle"
    shard_dir.mkdir(parents=True, exist_ok=True)
    (shard_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "gpu_idx": 0,
                "wall_seconds": 1.0,
                "aging_summary": aging_summary,
                "oracle_summary": {"gate_verdict": "PASS"},
                "drift_summary": {"mean_delta_c_k": 0.29888},
            }
        ),
        encoding="utf-8",
    )
    outputs = summarize_v2_run_directory(tmp_path)
    p0_report_path = outputs.get("p0_gate_report") or (tmp_path / "P0_GATE_REPORT.md")
    assert p0_report_path.is_file()
    report_txt = p0_report_path.read_text(encoding="utf-8")
    assert "## P0-6." in report_txt
    assert "## P0-7." in report_txt
    assert "median_crossover_age_pos_only=3.0" in report_txt
    assert "Handoff-h3" in report_txt
    assert "0.0320" in report_txt


# ---------------------------------------------------------------------------
# 7. Safetensors binary header preflight
# ---------------------------------------------------------------------------


def test_safetensors_header_preflight(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.safetensors"
    hdr = b'{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
    valid_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    ok, msg = validate_safetensors_header(valid_path)
    assert (ok, msg) == (True, "ok")

    lfs_path = tmp_path / "lfs_pointer.safetensors"
    lfs_path.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 123456789\n",
        encoding="utf-8",
    )
    ok_lfs, msg_lfs = validate_safetensors_header(lfs_path)
    assert ok_lfs is False
    assert "invalid safetensors header" in msg_lfs

    tiny_path = tmp_path / "tiny.safetensors"
    tiny_path.write_bytes(b"short")
    ok_tiny, msg_tiny = validate_safetensors_header(tiny_path)
    assert ok_tiny is False
    assert "too small" in msg_tiny


# ---------------------------------------------------------------------------
# 8. OnlineSelectorConfig.handoff_age & schedule mutators
# ---------------------------------------------------------------------------


def test_online_selector_handoff_age_and_mutators() -> None:
    from h20_suite.omnigen2_runtime import build_omnigen2_schedule, mutate_omnigen2_schedule_from_decision
    from h20_suite.online_selector import OnlineDecision, OnlineSelectorConfig
    from h20_suite.qwen_runtime import build_qwen_schedule, mutate_qwen_schedule_from_decision

    cfg_def = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0, 1))
    assert cfg_def.handoff_age == 0
    assert cfg_def.to_dict()["handoff_age"] == 0
    assert OnlineSelectorConfig.from_dict({k: v for k, v in cfg_def.to_dict().items() if k != "handoff_age"}).handoff_age == 0
    assert OnlineSelectorConfig.from_dict({**cfg_def.to_dict(), "handoff_age": None}).handoff_age == 0
    cfg_rt = OnlineSelectorConfig.from_dict({**cfg_def.to_dict(), "handoff_age": 4})
    assert cfg_rt.handoff_age == 4

    dec_reuse = OnlineDecision(
        per_ref_scores={0: 0.1, 1: 0.1},
        sensitive_ref=0,
        heterogeneity_ratio=1.0,
        reuse_refs=(0, 1),
        fresh_refs=(),
        fallback_mode="none",
        selected_anchor_idx=0,
    )
    dec_l25 = OnlineDecision(
        per_ref_scores={0: 0.1, 1: 0.1},
        sensitive_ref=0,
        heterogeneity_ratio=1.0,
        reuse_refs=(0, 1),
        fresh_refs=(),
        fallback_mode="late25",
        selected_anchor_idx=0,
    )

    # Qwen: normal reuse start=15, anchor=14; handoff_age=4 => steps 15..18 within(14), 19..27 cross(s)
    q_base = build_qwen_schedule("Native", 2, steps=28, branches=2)
    q_h0 = mutate_qwen_schedule_from_decision(
        q_base, dec_reuse, OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=15, within_anchor_step=14, handoff_age=0)
    )
    assert q_h0.bank_source == "same_asset"
    assert all(q_h0.actions[s][0][0] == "cross" for s in range(15, 28))

    q_h4 = mutate_qwen_schedule_from_decision(
        q_base, dec_reuse, OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=15, within_anchor_step=14, handoff_age=4)
    )
    assert q_h4.bank_source == "same_asset"
    assert all(q_h4.actions[s][b][k] == "within" and q_h4.origins[s][b][k] == 14 for s in range(15, 19) for b in (0, 1) for k in (0, 1))
    assert all(q_h4.actions[s][b][k] == "cross" and q_h4.origins[s][b][k] == s for s in range(19, 28) for b in (0, 1) for k in (0, 1))
    assert q_h4.within_capture_refs_for_call(14 * 2) == (0, 1)

    q_l25 = mutate_qwen_schedule_from_decision(
        q_base, dec_l25, OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=15, within_anchor_step=14, handoff_age=4)
    )
    assert all(q_l25.actions[s][0][0] == "within" and q_l25.origins[s][0][0] == 21 for s in range(22, 26))
    assert all(q_l25.actions[s][0][0] == "cross" and q_l25.origins[s][0][0] == s for s in range(26, 28))
    assert q_l25.within_capture_refs_for_call(21 * 2) == (0, 1)

    # Full within via huge handoff_age drops bank_source to "none"
    q_all_w = mutate_qwen_schedule_from_decision(
        q_base, dec_reuse, OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=15, within_anchor_step=14, handoff_age=50)
    )
    assert q_all_w.bank_source == "none"
    assert q_all_w.cross_calls_needed() == ()

    # H9QL smoke edge case: anc_s == probe_step (1 == 1) allows within-anchor reuse via proactive capture
    ql_smoke_base = build_qwen_schedule("Native", 2, steps=4, branches=1)
    ql_smoke_mut = mutate_qwen_schedule_from_decision(
        ql_smoke_base,
        dec_reuse,
        OnlineSelectorConfig(model="qwen", mode="cross", probe_step=1, probe_layers=(0,), reuse_start_cross=2, within_anchor_step=1, handoff_age=2),
    )
    assert all(ql_smoke_mut.actions[s][0][0] == "within" and ql_smoke_mut.origins[s][0][0] == 1 for s in range(2, 4))
    assert ql_smoke_mut.within_capture_refs_for_call(1) == (0, 1)

    # OmniGen2: normal reuse start=14, anchor=13; late25 start=21, anchor=20
    o_base = build_omnigen2_schedule("Native", 2, steps=28, branches=2)
    o_h4 = mutate_omnigen2_schedule_from_decision(
        o_base, dec_reuse, OnlineSelectorConfig(model="omnigen2", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=14, within_anchor_step=13, handoff_age=4)
    )
    assert o_h4.bank_source == "same_asset"
    assert all(o_h4.actions[s][b][k] == "within" and o_h4.origins[s][b][k] == 13 for s in range(14, 18) for b in (0, 1) for k in (0, 1))
    assert all(o_h4.actions[s][b][k] == "cross" and o_h4.origins[s][b][k] == s for s in range(18, 28) for b in (0, 1) for k in (0, 1))
    assert o_h4.within_capture_refs_for_call(13 * 2) == (0, 1)

    o_l25 = mutate_omnigen2_schedule_from_decision(
        o_base, dec_l25, OnlineSelectorConfig(model="omnigen2", mode="cross", probe_step=7, probe_layers=(0,), reuse_start_cross=14, within_anchor_step=13, handoff_age=4)
    )
    assert all(o_l25.actions[s][0][0] == "within" and o_l25.origins[s][0][0] == 20 for s in range(21, 25))
    assert all(o_l25.actions[s][0][0] == "cross" and o_l25.origins[s][0][0] == s for s in range(25, 28))
    assert o_l25.within_capture_refs_for_call(20 * 2) == (0, 1)


# ---------------------------------------------------------------------------
# 9. Non-inferiority 3-way oracle gate & strict same-MAC delta
# ---------------------------------------------------------------------------


def test_3way_oracle_non_inferiority_gate_and_same_mac_delta() -> None:
    from h20_suite.h8_p0_gates import _summarize_3way_oracle

    # Case A: quality regression masked by budget slack => STAY_2WAY_CROSS_FRESH
    rows_a = [
        {"case_id": "c0", "ref_actions": ["cross", "fresh"], "lpips": 0.030, "mac_speedup": 1.20, "e2e_speedup": 1.20},
        {"case_id": "c0", "ref_actions": ["cross", "within"], "lpips": 0.049, "mac_speedup": 1.24, "e2e_speedup": 1.24},
    ]
    res_a = _summarize_3way_oracle(rows_a)
    assert res_a["gate_verdict"] == "STAY_2WAY_CROSS_FRESH"
    assert res_a["by_budget"]["0.05"]["delta_mac_3way_vs_cf"] == 0.04
    assert res_a["by_budget"]["0.05"]["delta_lpips_3way_vs_cf"] == 0.019
    assert "delta_mac_3way_vs_cf_ci" in res_a["by_budget"]["0.05"]
    assert "delta_lpips_3way_vs_cf_ci" in res_a["by_budget"]["0.05"]

    # Case B: genuine non-inferior speedup => OPEN_3WAY_ROUTER
    rows_b = [
        {"case_id": "c0", "ref_actions": ["cross", "fresh"], "lpips": 0.030, "mac_speedup": 1.20, "e2e_speedup": 1.20},
        {"case_id": "c0", "ref_actions": ["cross", "within"], "lpips": 0.032, "mac_speedup": 1.28, "e2e_speedup": 1.28},
    ]
    res_b = _summarize_3way_oracle(rows_b)
    assert res_b["gate_verdict"] == "OPEN_3WAY_ROUTER"

    # Case C: strict same-MAC quality gain => OPEN_3WAY_ROUTER with negative same_mac_delta_lpips
    rows_c = [
        {"case_id": "c0", "ref_actions": ["cross", "fresh"], "lpips": 0.035, "mac_speedup": 1.20, "e2e_speedup": 1.20},
        {"case_id": "c0", "ref_actions": ["cross", "within"], "lpips": 0.022, "mac_speedup": 1.20, "e2e_speedup": 1.20},
    ]
    res_c = _summarize_3way_oracle(rows_c)
    assert res_c["gate_verdict"] == "OPEN_3WAY_ROUTER"
    assert res_c["by_budget"]["0.04"]["same_mac_delta_lpips_3way_vs_cf"] < 0.0

    # Case D: masked strict same-MAC win when a slightly faster candidate also fits under budget
    rows_d = [
        {"case_id": "c0", "ref_actions": ["cross", "fresh"], "lpips": 0.035, "mac_speedup": 1.20, "e2e_speedup": 1.20},
        {"case_id": "c0", "ref_actions": ["cross", "within"], "lpips": 0.015, "mac_speedup": 1.20, "e2e_speedup": 1.20},
        {"case_id": "c0", "ref_actions": ["within", "within"], "lpips": 0.039, "mac_speedup": 1.22, "e2e_speedup": 1.22},
    ]
    res_d = _summarize_3way_oracle(rows_d)
    assert res_d["gate_verdict"] == "OPEN_3WAY_ROUTER"
    assert res_d["by_budget"]["0.04"]["same_mac_delta_lpips_3way_vs_cf"] == -0.02

    # Case E: empty input does not crash
    res_empty = _summarize_3way_oracle([])
    assert res_empty["gate_verdict"] == "STAY_2WAY_CROSS_FRESH"


# ---------------------------------------------------------------------------
# 10. Per-branch aging curve, matched-MAC refresh parity & P0-7 H2D rendering
# ---------------------------------------------------------------------------


def test_per_branch_aging_curve_matched_mac_refresh_and_p0_7_h2d_rendering(tmp_path: Path) -> None:
    from h20_suite.h8_p0_gates import _compute_aging_crossover_curve, _summarize_aging_crossover
    from h20_suite.qwen_runtime import PreRopeQwenKVBank, build_aging_handoff_qwen_schedule
    from scripts.summarize_h20_v2 import summarize_v2_run_directory

    n_steps = 28
    std_start = 15
    within_anc = 14
    mid_ref = 21
    branches = 2
    base_vec = torch.ones((1, 4, 4), dtype=torch.float32)

    r0 = PreRopeQwenKVBank(payload_dtype="bf16", keep_on_device=False)
    r1 = PreRopeQwenKVBank(payload_dtype="bf16", keep_on_device=False)
    for b in range(branches):
        r1.entries[(within_anc * branches + b, 0, 0)] = (base_vec.clone(), base_vec.clone())
        for s in range(std_start, n_steps):
            age = s - within_anc
            r1_k = base_vec * (1.0 + 0.1 * age)
            dc_scale = 0.25 if b == 0 else 0.15
            r0_k = r1_k + base_vec * dc_scale
            r1.entries[(s * branches + b, 0, 0)] = (r1_k, r1_k)
            r0.entries[(s * branches + b, 0, 0)] = (r0_k, r0_k)

    rows, per_ref_co = _compute_aging_crossover_curve(
        r0, r1, case_id="c0", n_refs=1, probe_layers=(0,), branches=branches,
        within_anchor_step=within_anc, std_start_step=std_start, n_steps=n_steps,
        mid_refresh_step=mid_ref, eval_branches=(0, 1),
    )
    assert {r["branch"] for r in rows} == {0, 1}
    assert 0 in per_ref_co

    # Exact fresh-step parity: Within-MidRefresh-MatchedMAC vs Handoff-h4
    sc_h4 = build_aging_handoff_qwen_schedule(
        "Handoff-h4", 2, start_step=15, within_anchor_step=14, handoff_age_by_ref=[4, 4], steps=28, branches=2
    )
    sc_mm = build_aging_handoff_qwen_schedule(
        "Within-MidRefresh-MatchedMAC", 2, start_step=14, within_anchor_step=13, handoff_age_by_ref=[28, 28], refresh_steps=(21,), steps=28, branches=2
    )
    fresh_h4 = sum(1 for s in range(28) if sc_h4.actions[s][0][0] == "fresh")
    fresh_mm = sum(1 for s in range(28) if sc_mm.actions[s][0][0] == "fresh")
    assert fresh_h4 == 15
    assert fresh_mm == 15

    # OmniGen2-28 & Qwen-Lightning-8 fresh-step parity + _extract_h2d_metrics no double-count
    from h20_suite.h8_p0_gates import _extract_h2d_metrics
    from h20_suite.omnigen2_runtime import build_aging_handoff_omnigen2_schedule

    o_h4 = build_aging_handoff_omnigen2_schedule(
        "Handoff-h4", 2, start_step=14, within_anchor_step=13, handoff_age_by_ref=[4, 4], steps=28, branches=2
    )
    o_mm = build_aging_handoff_omnigen2_schedule(
        "Within-MidRefresh-MatchedMAC", 2, start_step=13, within_anchor_step=12, handoff_age_by_ref=[28, 28], refresh_steps=(21,), steps=28, branches=2
    )
    assert sum(1 for s in range(28) if o_h4.actions[s][0][0] == "fresh") == 14
    assert sum(1 for s in range(28) if o_mm.actions[s][0][0] == "fresh") == 14

    ql_h2 = build_aging_handoff_qwen_schedule(
        "Handoff-h2", 2, start_step=4, within_anchor_step=3, handoff_age_by_ref=[2, 2], steps=8, branches=1
    )
    ql_mm = build_aging_handoff_qwen_schedule(
        "Within-MidRefresh-MatchedMAC", 2, start_step=3, within_anchor_step=2, handoff_age_by_ref=[8, 8], refresh_steps=(6,), steps=8, branches=1
    )
    assert sum(1 for s in range(8) if ql_h2.actions[s][0][0] == "fresh") == 4
    assert sum(1 for s in range(8) if ql_mm.actions[s][0][0] == "fresh") == 4

    mib, wait_ms = _extract_h2d_metrics(
        {"h2d_bytes": 10 * 1024 * 1024, "timings": {"h2d_sync_wait_s": 0.003}, "ring_profile": {"wait_event_s": 0.002}}
    )
    assert mib == 10.0
    assert wait_ms == 3.0

    handoff_rows = [
        {"case_id": "c0", "arm": "Handoff-h0", "lpips": 0.045, "mac_speedup": 1.35, "e2e_speedup": 1.30, "cross_calls_needed": 26, "cross_ram_saving_pct": 0.0, "h2d_mib": 100.0, "h2d_wait_ms": 2.5},
        {"case_id": "c0", "arm": "Handoff-Cal12", "lpips": 0.032, "mac_speedup": 1.35, "e2e_speedup": 1.31, "cross_calls_needed": 18, "cross_ram_saving_pct": 30.8, "h2d_mib": 68.0, "h2d_wait_ms": 1.6},
        {"case_id": "c0", "arm": "Online-PerRef-Aging-Cal12", "lpips": 0.030, "mac_speedup": 1.28, "e2e_speedup": 1.25, "cross_calls_needed": 12, "cross_ram_saving_pct": 53.8, "h2d_mib": 44.0, "h2d_wait_ms": 1.1},
    ]
    asum = _summarize_aging_crossover(rows, handoff_rows)
    assert set(asum["by_branch_age"].keys()) == {"b0", "b1"}
    assert [a["arm"] for a in asum["handoff_by_arm"]] == ["Handoff-h0", "Handoff-Cal12", "Online-PerRef-Aging-Cal12"]
    assert asum["handoff_by_arm"][1]["mean_h2d_mib"] == 68.0

    shard_dir = tmp_path / "H8Q_p0_mech_oracle"
    shard_dir.mkdir(parents=True, exist_ok=True)
    (shard_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "gpu_idx": 0,
                "wall_seconds": 1.0,
                "cal12_handoff_selection": {"n_cal_cases": 4, "selected_h_cal": 4, "candidates": []},
                "aging_summary": asum,
                "oracle_summary": {
                    "gate_verdict": "STAY_2WAY_CROSS_FRESH",
                    "by_budget": {
                        "0.05": {
                            "n_cases": 1,
                            "oracle_cross_fresh": {"mean_mac_speedup": 1.2, "mean_lpips": 0.03},
                            "oracle_3way": {"mean_mac_speedup": 1.2, "mean_lpips": 0.03},
                            "delta_mac_3way_vs_cf": 0.0,
                            "delta_lpips_3way_vs_cf": 0.0,
                            "same_mac_delta_lpips_3way_vs_cf": 0.0,
                        }
                    },
                },
                "drift_summary": {"mean_delta_c_k": 0.25},
            }
        ),
        encoding="utf-8",
    )
    outputs = summarize_v2_run_directory(tmp_path)
    p0_txt = (outputs.get("p0_gate_report") or (tmp_path / "P0_GATE_REPORT.md")).read_text(encoding="utf-8")
    assert "Mean H2D(MiB)" in p0_txt
    assert "H2D Wait(ms)" in p0_txt
    assert "h_cal=4" in p0_txt
    assert "b0" in p0_txt and "b1" in p0_txt
