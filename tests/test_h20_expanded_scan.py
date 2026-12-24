# SPDX-License-Identifier: Apache-2.0
"""Wave 3 comprehensive CPU unit tests for H11 expanded scan, Wave 1B/2A fixes, N1/N3, and summarizer."""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.contract import SCARefPlan
from h20_suite.flux2_runtime import (
    Flux2C1Cache,
    Flux2PreRopeStepBank,
    mutate_flux2_plans_from_decision,
    run_flux2_request,
)
from h20_suite.h10_aging_main import _annotate_aging_row
from h20_suite.h11_expanded_scan import (
    compute_non_additive_lpips_interaction,
    enforce_honest_operating_point_label,
    parse_h11_blocks,
    parse_h11_models,
    select_block_b_anchors,
    select_val_candidates_from_cal_scan,
    select_visual_audit_buckets,
)
from h20_suite.h6_matrix_closure import _record_eval_row
from h20_suite.metrics import OfflineClipImageMetric, OfflineLpipsMetric
from h20_suite.naive_baselines import (
    run_qwen_online_plus_cachedit,
    run_qwen_online_plus_teacache,
)
from h20_suite.noisy_ffn_skip import (
    LateCFGExtrapolationConfig,
    LateCFGExtrapolationState,
    WholeSiteNoisyFFNConfig,
    WholeSiteNoisyFFNController,
    build_obs_steps,
    build_whole_site_skip_plan,
    default_layer_groups,
)
from h20_suite.omnigen2_runtime import (
    OmniGen2Bundle,
    PerRefOmniGen2SCARuntime,
    PreRopeOmniGen2KVBank,
    build_omnigen2_schedule,
    mutate_omnigen2_schedule_from_decision,
    run_omnigen2_online_plus_cachedit,
    run_omnigen2_online_plus_teacache,
)
from h20_suite.online_selector import (
    OnlineDecision,
    OnlineSelectorConfig,
    apply_structural_guard_to_decision,
    decide_per_ref_action,
    diagnose_fallback_reasons_from_rows,
    evaluate_structural_guard,
    resolve_per_ref_aging_params,
)
from h20_suite.qwen_runtime import (
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    build_qwen_schedule,
    mutate_qwen_schedule_from_decision,
)
from scripts.summarize_h20_v2 import summarize_v2_run_directory


def _make_decision(
    *,
    scores: dict[int, float] | None = None,
    reuse_refs: tuple[int, ...] = (0, 1),
    fresh_refs: tuple[int, ...] = (),
    fallback_mode: str = "none",
    fallback_reason: str = "none",
) -> OnlineDecision:
    sc = {0: 0.1, 1: 0.1} if scores is None else dict(scores)
    return OnlineDecision(
        per_ref_scores=sc,
        sensitive_ref=max(sc, key=lambda k: sc[k]) if sc else 0,
        heterogeneity_ratio=1.0,
        reuse_refs=reuse_refs,
        fresh_refs=fresh_refs,
        fallback_mode=fallback_mode,  # type: ignore[arg-type]
        selected_anchor_idx=0,
        fallback_reason=fallback_reason,
    )


def _count_schedule_steps(sched: Any, refresh_steps: tuple[int, ...] = ()) -> tuple[int, int, int, int]:
    refresh_set = {int(r) for r in refresh_steps if 0 <= int(r) < sched.steps}
    n_fresh = n_within = n_cross = n_refresh = 0
    for s in range(sched.steps):
        acts = {
            sched.actions[s][b][k]
            for b in range(sched.branches)
            for k in range(sched.n_refs)
        }
        has_w = "within" in acts
        has_c = "cross" in acts
        if has_w:
            n_within += 1
        if has_c:
            n_cross += 1
        if not has_w and not has_c:
            n_fresh += 1
        if s in refresh_set and not has_w and not has_c:
            n_refresh += 1
    return n_fresh, n_within, n_cross, n_refresh


# ---------------------------------------------------------------------------
# 1. anc_s >= probe_step fix & refresh_steps schedule tests
# ---------------------------------------------------------------------------


def test_anc_s_ge_probe_step_and_refresh_steps_schedules() -> None:
    dec = _make_decision()

    # OmniGen2 s0=8, probe=7, h=6 -> 6 within steps (8..13, origin=7) + 14 cross steps (14..27)
    o_base = build_omnigen2_schedule("Native", 2, steps=28, branches=2)
    o_cfg = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=7,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=6,
    )
    o_mut = mutate_omnigen2_schedule_from_decision(o_base, dec, o_cfg)
    assert o_mut.bank_source == "same_asset"
    assert all(
        o_mut.actions[s][b][k] == "within" and o_mut.origins[s][b][k] == 7
        for s in range(8, 14)
        for b in (0, 1)
        for k in (0, 1)
    )
    assert all(
        o_mut.actions[s][b][k] == "cross" and o_mut.origins[s][b][k] == s
        for s in range(14, 28)
        for b in (0, 1)
        for k in (0, 1)
    )
    assert o_mut.within_capture_refs_for_call(7 * 2) == (0, 1)
    assert _count_schedule_steps(o_mut) == (8, 6, 14, 0)

    # OmniGen2 refresh_steps=(16,) -> 16 fresh, 17..22 within(16), 23..27 cross
    o_ref_cfg = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=7,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=6,
        refresh_steps=(16,),
    )
    o_ref = mutate_omnigen2_schedule_from_decision(o_base, dec, o_ref_cfg)
    assert all(o_ref.actions[16][b][k] == "fresh" and o_ref.origins[16][b][k] is None for b in (0, 1) for k in (0, 1))
    assert all(
        o_ref.actions[s][b][k] == "within" and o_ref.origins[s][b][k] == 16
        for s in range(17, 23)
        for b in (0, 1)
        for k in (0, 1)
    )
    assert all(
        o_ref.actions[s][b][k] == "cross" and o_ref.origins[s][b][k] == s
        for s in range(23, 28)
        for b in (0, 1)
        for k in (0, 1)
    )
    assert o_ref.within_capture_refs_for_call(7 * 2) == (0, 1)
    assert o_ref.within_capture_refs_for_call(16 * 2) == (0, 1)
    assert _count_schedule_steps(o_ref, refresh_steps=(16,)) == (9, 12, 7, 1)

    # Qwen s0=8, probe=4, h=6, refresh_steps=(16,)
    q_base = build_qwen_schedule("Native", 2, steps=28, branches=2)
    q_ref_cfg = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=6,
        refresh_steps=(16,),
    )
    q_ref = mutate_qwen_schedule_from_decision(q_base, dec, q_ref_cfg)
    assert all(q_ref.actions[s][b][k] == "within" and q_ref.origins[s][b][k] == 7 for s in range(8, 14) for b in (0, 1) for k in (0, 1))
    assert all(q_ref.actions[s][b][k] == "cross" and q_ref.origins[s][b][k] == s for s in (14, 15) for b in (0, 1) for k in (0, 1))
    assert all(q_ref.actions[16][b][k] == "fresh" and q_ref.origins[16][b][k] is None for b in (0, 1) for k in (0, 1))
    assert all(q_ref.actions[s][b][k] == "within" and q_ref.origins[s][b][k] == 16 for s in range(17, 23) for b in (0, 1) for k in (0, 1))
    assert all(q_ref.actions[s][b][k] == "cross" and q_ref.origins[s][b][k] == s for s in range(23, 28) for b in (0, 1) for k in (0, 1))
    assert _count_schedule_steps(q_ref, refresh_steps=(16,)) == (9, 12, 7, 1)

    # Full-within coverage sets bank_source == "none" and cross_calls_needed() == ()
    o_full_w = mutate_omnigen2_schedule_from_decision(
        o_base,
        dec,
        OnlineSelectorConfig(
            model="omnigen2",
            mode="cross",
            probe_step=7,
            probe_layers=(0,),
            reuse_start_cross=8,
            within_anchor_step=7,
            handoff_age=30,
        ),
    )
    q_full_w = mutate_qwen_schedule_from_decision(
        q_base,
        dec,
        OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=4,
            probe_layers=(0,),
            reuse_start_cross=8,
            within_anchor_step=7,
            handoff_age=30,
        ),
    )
    assert o_full_w.bank_source == "none" and o_full_w.cross_calls_needed() == ()
    assert q_full_w.bank_source == "none" and q_full_w.cross_calls_needed() == ()


# ---------------------------------------------------------------------------
# 2. Real refresh anchor capture & proactive probe_step capture contract tests
# ---------------------------------------------------------------------------


def _build_tiny_qwen_runtime_cpu(*, steps: int = 20) -> tuple[PerRefQwenSCARuntime, list[Image.Image], PreRopeQwenKVBank, Any]:
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

    torch.manual_seed(11)
    mq = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        guidance_embeds=False,
        axes_dims_rope=(4, 6, 6),
        zero_cond_t=True,
    ).to(torch.bfloat16)
    mq.eval()

    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)

    class _StubImgProc:
        def resize(self, img: Image.Image, h: int, w: int) -> Image.Image:
            return img.resize((w, h))

        def preprocess(self, img: Image.Image, h: int, w: int) -> torch.Tensor:
            arr = torch.from_numpy(np.asarray(img.resize((w, h))).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
            return arr.unsqueeze(0)

        def postprocess(self, x: torch.Tensor, output_type: str = "pil") -> list[Image.Image]:
            del output_type
            arr = ((x[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            return [Image.fromarray(arr).convert("RGB")]

    class _StubTextEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = SimpleNamespace(
                language_model=nn.Identity(),
                visual=nn.Identity(),
            )

    class _StubVAE:
        dtype = torch.bfloat16
        config = SimpleNamespace(latents_mean=[0.0] * 16, latents_std=[1.0] * 16, z_dim=16)

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del return_dict
            up = F.interpolate(z[:, :3, 0].float(), scale_factor=8, mode="nearest").unsqueeze(2)
            return (up.to(torch.bfloat16),)

    class _StubPipe:
        _execution_device = torch.device("cpu")
        vae_scale_factor = 8
        transformer = mq
        scheduler = sched
        image_processor = _StubImgProc()
        text_encoder = _StubTextEnc()
        vae = _StubVAE()
        _num_timesteps = steps

        def encode_prompt(self, *, image: Any, prompt: str, device: Any, num_images_per_prompt: int, max_sequence_length: int):
            del image, num_images_per_prompt, max_sequence_length
            n_tok = 4 if not prompt else 5
            return torch.ones((1, n_tok, 16), device=device, dtype=torch.bfloat16), torch.ones((1, n_tok), device=device, dtype=torch.bool)

        def _encode_vae_image(self, image: torch.Tensor, generator: Any) -> torch.Tensor:
            del generator
            return F.avg_pool2d(image[:, :, 0], kernel_size=8, stride=8).repeat(1, 6, 1, 1)[:, :16].unsqueeze(2).to(torch.bfloat16)

        @staticmethod
        def _pack_latents(latents: torch.Tensor, bs: int, ch: int, h: int, w: int) -> torch.Tensor:
            # Pack [B, 16, 1, 8, 8] -> [B, 16, 64]
            x = latents[:, :, 0].reshape(bs, ch, h // 2, 2, w // 2, 2)
            x = x.permute(0, 2, 4, 1, 3, 5).reshape(bs, (h // 2) * (w // 2), ch * 4)
            return x

        @staticmethod
        def _unpack_latents(latents: torch.Tensor, h: int, w: int, vae_scale_factor: int) -> torch.Tensor:
            lh, lw = h // vae_scale_factor, w // vae_scale_factor
            x = latents.reshape(1, lh // 2, lw // 2, 16, 2, 2)
            return x.permute(0, 3, 1, 4, 2, 5).reshape(1, 16, 1, lh, lw)

        def prepare_latents(self, vae_tensors, batch_size, num_channels_latents, height, width, dtype, dev, generator, latents):
            del latents
            lh, lw = height // 8, width // 8
            noisy = torch.randn((batch_size, (lh // 2) * (lw // 2), num_channels_latents * 4), generator=generator, dtype=dtype, device=dev)
            refs = []
            for t in vae_tensors:
                enc = self._encode_vae_image(t.to(dev, dtype), generator)
                refs.append(self._pack_latents(enc, batch_size, num_channels_latents, lh, lw))
            return noisy, torch.cat(refs, dim=1)

    rt = PerRefQwenSCARuntime(_StubPipe(), height=64, width=64, cfg=4.0)  # type: ignore[arg-type]
    imgs = [Image.new("RGB", (64, 64), (200, 40, 40)), Image.new("RGB", (64, 64), (40, 180, 70))]
    # Prepopulate cross bank for all steps & layers so any post-handoff cross step succeeds on CPU
    bank = PreRopeQwenKVBank(payload_dtype="bf16", group_sizes=[16, 16, 16], n_layers=2)
    for call_id in range(steps * 2):
        for l_i in (0, 1):
            for rk in (0, 1):
                bank.entries[(call_id, l_i, rk)] = (
                    torch.randn((1, 16, 2, 16), dtype=torch.bfloat16),
                    torch.randn((1, 16, 2, 16), dtype=torch.bfloat16),
                )

    class _AlwaysReuseObserver:
        def __init__(self, cfg: OnlineSelectorConfig) -> None:
            self.cfg = cfg
            self.probe_step = int(cfg.probe_step)
            self.probe_layers = frozenset(cfg.probe_layers)
            self.sketch_banks: list[Any] = []
            self.decision: OnlineDecision | None = None

        def observe_layer(self, layer_idx: int, ref_k: int, k_pre_gpu: torch.Tensor) -> None:
            del layer_idx, ref_k, k_pre_gpu

        def finalize_and_decide(self) -> OnlineDecision:
            self.decision = _make_decision(scores={0: 0.05, 1: 0.05}, reuse_refs=(0, 1), fresh_refs=())
            return self.decision

    return rt, imgs, bank, _AlwaysReuseObserver


def test_real_refresh_anchor_capture_contract_qwen_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    rt, imgs, bank, ObsCls = _build_tiny_qwen_runtime_cpu(steps=20)
    captured_within: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    orig_put = PreRopeQwenKVBank.put_from_device

    def _spy_put(self, call: int, layer_idx: int, ref_k: int, k_pre: torch.Tensor, v_raw: torch.Tensor, copy_stream: Any = None) -> None:
        if self.keep_on_device:
            captured_within.append((int(call), int(layer_idx), int(ref_k), k_pre.detach().clone(), v_raw.detach().clone()))
        return orig_put(self, call, layer_idx, ref_k, k_pre, v_raw, copy_stream=copy_stream)

    monkeypatch.setattr(PreRopeQwenKVBank, "put_from_device", _spy_put)

    # Case 1: refresh_steps=(16,) with s0=8, probe=4, h=4
    cfg_ref = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=4,
        refresh_steps=(16,),
    )
    sched0 = build_qwen_schedule("Native", 2, steps=20, branches=2)
    im1, _, st1 = rt.generate(
        imgs,
        "edit cat",
        image_hashes=["h0", "h1"],
        schedule=sched0,
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        online_observer=ObsCls(cfg_ref),
        seed=1,
    )
    assert im1 is not None
    aa = st1["action_audit"]
    cap_steps = {entry[0] for entry in aa["actual_within_anchor_captures"]}
    assert 7 in cap_steps
    assert 16 in cap_steps
    assert 7 in aa["actual_within_origins_read"]
    assert 16 in aa["actual_within_origins_read"]
    assert aa["n_refresh_steps"] == 1

    # Verify refreshed anchor tensor at step 16 (call 32, layer 1) actually differs from step 7 (call 14, layer 1)
    k_step7 = next(t[3] for t in captured_within if t[0] == 14 and t[1] == 1 and t[2] == 0)
    k_step16 = next(t[3] for t in captured_within if t[0] == 32 and t[1] == 1 and t[2] == 0)
    assert float((k_step16.float() - k_step7.float()).abs().max().item()) > 1e-4

    # Case 2: proactive probe_step within-anchor capture when anc_s == probe_step (s0=8, probe=7, h=4)
    captured_within.clear()
    cfg_proactive = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=7,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=4,
    )
    im2, _, st2 = rt.generate(
        imgs,
        "edit dog",
        image_hashes=["h0", "h1"],
        schedule=build_qwen_schedule("Native", 2, steps=14, branches=2),
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        online_observer=ObsCls(cfg_proactive),
        seed=2,
    )
    assert im2 is not None
    aa2 = st2["action_audit"]
    assert 7 in {entry[0] for entry in aa2["actual_within_anchor_captures"]}
    assert 7 in aa2["actual_within_origins_read"]
    assert any(c[0] == 14 for c in captured_within)


def _build_tiny_fake_omnigen2_runtime_cpu() -> tuple[PerRefOmniGen2SCARuntime, list[Image.Image], PreRopeOmniGen2KVBank]:
    """Minimal self-contained fake OmniGen2 bundle on CPU without importing external transformer_omnigen2.py."""
    torch.manual_seed(23)
    hidden_size = 60
    q_heads = 2
    kv_heads = 1
    head_dim = 30
    text_dim = 16

    class _FakeOmniAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(hidden_size, q_heads * head_dim, bias=False)
            self.to_k = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
            self.to_v = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
            self.norm_q = nn.LayerNorm(head_dim)
            self.norm_k = nn.LayerNorm(head_dim)
            self.to_out = nn.ModuleList([nn.Linear(q_heads * head_dim, hidden_size, bias=False), nn.Identity()])
            self.scale = head_dim**-0.5

    class _FakeOmniLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.modulation = False
            self.norm1 = nn.LayerNorm(hidden_size)
            self.norm2 = nn.LayerNorm(hidden_size)
            self.ffn_norm1 = nn.LayerNorm(hidden_size)
            self.ffn_norm2 = nn.LayerNorm(hidden_size)
            self.attn = _FakeOmniAttn()
            self.feed_forward = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2, bias=False),
                nn.GELU(),
                nn.Linear(hidden_size * 2, hidden_size, bias=False),
            )

        def forward(self, hs: torch.Tensor, attn_mask: torch.Tensor, rot: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
            del attn_mask, rot, temb
            n = self.norm1(hs)
            q = self.attn.to_q(n).view(1, -1, q_heads, head_dim).transpose(1, 2)
            k = self.attn.to_k(n).view(1, -1, kv_heads, head_dim).transpose(1, 2).repeat_interleave(q_heads // kv_heads, dim=1)
            v = self.attn.to_v(n).view(1, -1, kv_heads, head_dim).transpose(1, 2).repeat_interleave(q_heads // kv_heads, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, scale=self.attn.scale).transpose(1, 2).reshape(1, -1, hidden_size)
            hs = hs + self.norm2(self.attn.to_out[1](self.attn.to_out[0](out)))
            return hs + self.ffn_norm2(self.feed_forward(self.ffn_norm1(hs)))

    class _FakeOmniTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                patch_size=2,
                hidden_size=hidden_size,
                num_attention_heads=q_heads,
                num_kv_heads=kv_heads,
                in_channels=16,
                axes_lens=(256, 256, 256),
            )
            self.layers = nn.ModuleList([_FakeOmniLayer(), _FakeOmniLayer()])
            self.context_refiner = nn.ModuleList([])
            self.noise_refiner = nn.ModuleList([])
            self.ref_image_refiner = nn.ModuleList([])
            self.t_proj = nn.Linear(1, hidden_size)
            self.c_proj = nn.Linear(text_dim, hidden_size, bias=False)
            self.x_embedder = nn.Linear(16 * 4, hidden_size, bias=False)
            self.ref_image_patch_embedder = nn.Linear(16 * 4, hidden_size, bias=False)
            self.image_index_embedding = nn.Parameter(torch.zeros(4, 1, hidden_size))
            self.out_proj = nn.Linear(hidden_size, 16 * 4, bias=False)

        def time_caption_embed(self, timestep: torch.Tensor, text_hidden_states: torch.Tensor, dtype: torch.dtype):
            temb = self.t_proj(timestep.reshape(1, 1).to(dtype))
            txt_emb = self.c_proj(text_hidden_states.to(dtype))
            return temb, txt_emb

        def flat_and_pad_to_seq(self, hs_list: list[torch.Tensor], ref_image_hidden_states: list[list[torch.Tensor]] | None):
            p = 2
            hs = hs_list[0]
            h, w = int(hs.shape[-2]), int(hs.shape[-1])
            l_img = [(h // p) * (w // p)]
            pad_hs = hs.unfold(1, p, p).unfold(2, p, p).permute(1, 2, 0, 3, 4).reshape(1, l_img[0], -1)
            img_mask = torch.ones((1, l_img[0]), dtype=torch.bool)
            if ref_image_hidden_states and ref_image_hidden_states[0]:
                refs = ref_image_hidden_states[0]
                l_ref = [[(int(r.shape[-2]) // p) * (int(r.shape[-1]) // p) for r in refs]]
                ref_sz = [[(int(r.shape[-2]), int(r.shape[-1])) for r in refs]]
                pad_refs = [
                    r.unfold(1, p, p).unfold(2, p, p).permute(1, 2, 0, 3, 4).reshape(1, (int(r.shape[-2]) // p) * (int(r.shape[-1]) // p), -1)
                    for r in refs
                ]
                pad_ref_hs = torch.cat(pad_refs, dim=1)
                ref_mask = torch.ones((1, pad_ref_hs.shape[1]), dtype=torch.bool)
            else:
                l_ref = [[]]
                ref_sz = [[]]
                pad_ref_hs = pad_hs.new_zeros((1, 0, pad_hs.shape[-1]))
                ref_mask = torch.zeros((1, 0), dtype=torch.bool)
            return pad_hs, pad_ref_hs, img_mask, ref_mask, l_ref, l_img, ref_sz, [(h, w)]

        def rope_embedder(self, freqs_cis, text_attention_mask, l_eff_ref_len, l_eff_img_len, ref_img_sizes, img_sizes, device):
            del freqs_cis, ref_img_sizes, img_sizes
            cap_len = int(text_attention_mask[0].sum().item())
            tot_ref = sum(l_eff_ref_len[0])
            img_len = int(l_eff_img_len[0])
            seq_len = cap_len + tot_ref + img_len
            ctx_rot = torch.ones((1, cap_len, head_dim // 2), dtype=torch.complex64, device=device)
            ref_rot = torch.ones((1, tot_ref, head_dim // 2), dtype=torch.complex64, device=device)
            noi_rot = torch.ones((1, img_len, head_dim // 2), dtype=torch.complex64, device=device)
            full_rot = torch.ones((1, seq_len, head_dim // 2), dtype=torch.complex64, device=device)
            return ctx_rot, ref_rot, noi_rot, full_rot, [cap_len], [seq_len]

        def img_patch_embed_and_refine(self, pad_hs, pad_ref_hs, img_mask, ref_img_mask, noi_rot, ref_rot, l_eff_ref_len, l_eff_img_len, temb):
            del img_mask, ref_img_mask, noi_rot, ref_rot, temb
            parts = []
            if sum(l_eff_ref_len[0]) > 0:
                parts.append(self.ref_image_patch_embedder(pad_ref_hs))
            parts.append(self.x_embedder(pad_hs))
            return torch.cat(parts, dim=1)

        def norm_out(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            # Project hidden_size -> patchified 16*4 channels while adding slight temb dependence
            return self.out_proj(x) + 0.01 * temb.mean().to(x.dtype)

        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            text_hidden_states: torch.Tensor,
            freqs_cis: Any,
            text_attention_mask: torch.Tensor,
            ref_image_hidden_states: list[list[torch.Tensor]] | None = None,
            attention_kwargs: dict[str, Any] | None = None,
            return_dict: bool = False,
        ):
            del attention_kwargs, return_dict
            temb, txt_emb = self.time_caption_embed(timestep, text_hidden_states, hidden_states.dtype)
            pad_hs, pad_ref_hs, img_m, ref_m, l_ref, l_img, ref_sz, img_sz = self.flat_and_pad_to_seq(
                [hidden_states[0]], ref_image_hidden_states
            )
            _, ref_rot, noi_rot, full_rot, enc_sl, seq_sl = self.rope_embedder(
                freqs_cis, text_attention_mask, l_ref, l_img, ref_sz, img_sz, hidden_states.device
            )
            comb = self.img_patch_embed_and_refine(pad_hs, pad_ref_hs, img_m, ref_m, noi_rot, ref_rot, l_ref, l_img, temb)
            joint = torch.cat([txt_emb[:, : enc_sl[0]], comb], dim=1)
            mask = torch.ones((1, seq_sl[0]), dtype=torch.bool, device=hidden_states.device)
            for layer in self.layers:
                joint = layer(joint, mask, full_rot, temb)
            noisy = self.norm_out(joint[:, -l_img[0] :], temb)
            hp, wp = img_sz[0][0] // 2, img_sz[0][1] // 2
            out = _FakeTrMod.rearrange(noisy[0], "(h w) (p1 p2 c) -> c (h p1) (w p2)", h=hp, w=wp, p1=2, p2=2)
            return out.unsqueeze(0)

    class _FakeTrMod:
        @staticmethod
        def apply_rotary_emb(x: torch.Tensor, freqs: torch.Tensor, use_real: bool = False) -> torch.Tensor:
            del use_real
            # x: [B, S, H, D], freqs: [1, S, D//2] complex
            xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
            xr = torch.view_as_real(xc * freqs[:, : x.shape[1]].unsqueeze(2)).flatten(-2)
            return xr.to(x.dtype)

        @staticmethod
        def rearrange(x: torch.Tensor, pattern: str, **axes: int) -> torch.Tensor:
            del pattern
            h, w, p1, p2 = axes["h"], axes["w"], axes["p1"], axes["p2"]
            c = x.shape[-1] // (p1 * p2)
            return x.reshape(h, w, p1, p2, c).permute(4, 0, 2, 1, 3).reshape(c, h * p1, w * p2)

        class Transformer2DModelOutput:
            def __init__(self, sample: Any) -> None:
                self.sample = sample

    class _StubVAE:
        dtype = torch.bfloat16
        config = SimpleNamespace(shift_factor=0.0, scaling_factor=0.5)

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            z = F.avg_pool2d(x, kernel_size=8, stride=8).repeat(1, 6, 1, 1)[:, :16].to(torch.bfloat16)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z))

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del return_dict
            return (F.interpolate(z[:, :3].float(), scale_factor=8, mode="nearest").clamp(-1.0, 1.0).to(torch.bfloat16),)

    class _StubVisual(nn.Module):
        def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor | None = None, return_dict: bool = True, output_hidden_states: bool = False):
            del grid_thw, return_dict, output_hidden_states
            return SimpleNamespace(pooler_output=torch.zeros((1, text_dim)))

    class _StubMLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _StubVisual()

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, pixel_values=None, image_grid_thw=None, output_hidden_states: bool = True, use_cache: bool = False):
            del attention_mask, pixel_values, image_grid_thw, output_hidden_states, use_cache
            return SimpleNamespace(hidden_states=(torch.ones((1, input_ids.shape[1], text_dim), dtype=torch.bfloat16),))

    class _Batch(dict):
        def to(self, dev: Any) -> "_Batch":
            return _Batch({k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in self.items()})

        def __getattr__(self, item: str) -> Any:
            return self[item]

    class _StubProcessor:
        def __init__(self) -> None:
            self.tokenizer = lambda txt, **kw: _Batch({"input_ids": torch.ones((1, 4), dtype=torch.long), "attention_mask": torch.ones((1, 4), dtype=torch.bool)})

        def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False) -> str:
            del msgs, tokenize, add_generation_prompt
            return "prompt"

        def __call__(self, *, text: list[str], images: list[Image.Image] | None = None, padding: bool = True, return_tensors: str = "pt") -> _Batch:
            del text, padding, return_tensors
            out: dict[str, Any] = {"input_ids": torch.ones((1, 6), dtype=torch.long), "attention_mask": torch.ones((1, 6), dtype=torch.bool)}
            if images:
                out["pixel_values"] = torch.zeros((4 * len(images), 12))
                out["image_grid_thw"] = torch.tensor([[1, 2, 2] for _ in images], dtype=torch.long)
            return _Batch(out)

    class _StubOmniScheduler:
        def __init__(self) -> None:
            self.timesteps = torch.empty(0)
            self.sigmas = torch.empty(0)

        def set_timesteps(self, num_inference_steps: int, device: Any = None, num_tokens: int | None = None) -> None:
            del num_tokens
            self.timesteps = torch.linspace(1.0, 1.0 / max(1, int(num_inference_steps)), int(num_inference_steps), device=device)
            self.sigmas = torch.cat([self.timesteps, torch.zeros((1,), device=device)])

        def step(self, pred: torch.Tensor, t: torch.Tensor, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del t, return_dict
            return (latents - 0.05 * pred.to(latents.dtype),)

    tr = _FakeOmniTransformer().to(torch.bfloat16)
    tr.eval()
    bundle = OmniGen2Bundle(
        transformer=tr,
        vae=_StubVAE(),
        mllm=_StubMLLM(),
        processor=_StubProcessor(),
        scheduler=_StubOmniScheduler(),
        freqs_cis=[torch.ones((1, 64, head_dim // 2), dtype=torch.complex64)],
        device=torch.device("cpu"),
        transformer_mod=_FakeTrMod,
    )
    rt = PerRefOmniGen2SCARuntime(bundle, height=64, width=64, text_guidance_scale=3.0, image_guidance_scale=1.5)
    imgs = [Image.new("RGB", (64, 64), (210, 40, 40)), Image.new("RGB", (64, 64), (40, 210, 80))]
    bank = PreRopeOmniGen2KVBank(payload_dtype="bf16", group_size=30, n_layers=2)
    for c_id in range(20 * 2):
        for l_i in (0, 1):
            for rk in (0, 1):
                bank.entries[(c_id, l_i, rk)] = (
                    torch.randn((1, 16, kv_heads, head_dim), dtype=torch.bfloat16),
                    torch.randn((1, 16, kv_heads, head_dim), dtype=torch.bfloat16),
                )
    return rt, imgs, bank


def test_real_refresh_anchor_capture_contract_omnigen2_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    rt, imgs, bank = _build_tiny_fake_omnigen2_runtime_cpu()
    captured_within: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    orig_put = PreRopeOmniGen2KVBank.put_from_device

    def _spy_put(self, call: int, layer_idx: int, ref_k: int, k_pre: torch.Tensor, v_raw: torch.Tensor, copy_stream: Any = None) -> None:
        if self.keep_on_device:
            captured_within.append((int(call), int(layer_idx), int(ref_k), k_pre.detach().clone(), v_raw.detach().clone()))
        return orig_put(self, call, layer_idx, ref_k, k_pre, v_raw, copy_stream=copy_stream)

    monkeypatch.setattr(PreRopeOmniGen2KVBank, "put_from_device", _spy_put)

    class _AlwaysReuseObs:
        def __init__(self, cfg: OnlineSelectorConfig) -> None:
            self.cfg = cfg
            self.probe_step = int(cfg.probe_step)
            self.probe_layers = frozenset(cfg.probe_layers)
            self.sketch_banks: list[Any] = []
            self.decision: OnlineDecision | None = None

        def observe_layer(self, layer_idx: int, ref_k: int, k_pre_gpu: torch.Tensor) -> None:
            del layer_idx, ref_k, k_pre_gpu

        def finalize_and_decide(self) -> OnlineDecision:
            self.decision = _make_decision(scores={0: 0.05, 1: 0.05}, reuse_refs=(0, 1), fresh_refs=())
            return self.decision

    # Refresh at step 16 with s0=8, probe=4, h=4
    cfg_ref = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=4,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=4,
        refresh_steps=(16,),
    )
    im1, _, st1 = rt.generate(
        imgs,
        "edit",
        image_hashes=["h0", "h1"],
        schedule=build_omnigen2_schedule("Native", 2, steps=20),
        num_inference_steps=20,
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        online_observer=_AlwaysReuseObs(cfg_ref),  # type: ignore[arg-type]
        seed=1,
    )
    assert im1 is not None
    aa1 = st1["action_audit"]
    assert 7 in {x[0] for x in aa1["actual_within_anchor_captures"]}
    assert 16 in {x[0] for x in aa1["actual_within_anchor_captures"]}
    assert 7 in aa1["actual_within_origins_read"]
    assert 16 in aa1["actual_within_origins_read"]
    k7 = next(t[3] for t in captured_within if t[0] == 14 and t[1] == 1 and t[2] == 0)
    k16 = next(t[3] for t in captured_within if t[0] == 32 and t[1] == 1 and t[2] == 0)
    assert float((k16.float() - k7.float()).abs().max().item()) > 1e-4

    # Proactive probe_step capture when anc_s == probe_step (s0=8, probe=7, h=4)
    captured_within.clear()
    cfg_pro = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=7,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        handoff_age=4,
    )
    im2, _, st2 = rt.generate(
        imgs,
        "edit",
        image_hashes=["h0", "h1"],
        schedule=build_omnigen2_schedule("Native", 2, steps=14),
        num_inference_steps=14,
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        online_observer=_AlwaysReuseObs(cfg_pro),  # type: ignore[arg-type]
        seed=2,
    )
    assert im2 is not None
    aa2 = st2["action_audit"]
    assert 7 in {x[0] for x in aa2["actual_within_anchor_captures"]}
    assert 7 in aa2["actual_within_origins_read"]


# ---------------------------------------------------------------------------
# 3. Per-ref handoff_age_by_tier & tiered_start_steps tests
# ---------------------------------------------------------------------------


def test_per_ref_aging_params_and_tiered_start_steps() -> None:
    dec2 = _make_decision(scores={0: 0.10, 1: 0.30}, reuse_refs=(0, 1))
    dec3 = _make_decision(scores={0: 0.10, 1: 0.25, 2: 0.35}, reuse_refs=(0, 1, 2))

    # 1-tier mapping
    s1, h1 = resolve_per_ref_aging_params(
        dec2,
        OnlineSelectorConfig(model="qwen", mode="cross", probe_step=4, tau_reuse=0.40, handoff_age_by_tier=(5,), reuse_start_cross=10),
        2,
    )
    assert s1 == {0: 10, 1: 10}
    assert h1 == {0: 5, 1: 5}

    # 2-tier mapping + tiered_start_steps
    s2, h2 = resolve_per_ref_aging_params(
        dec2,
        OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=4,
            tau_reuse=0.40,
            tier_low_ratio=0.5,
            handoff_age_by_tier=(6, 2),
            tiered_start_steps=(10, 14),
        ),
        2,
    )
    assert s2 == {0: 10, 1: 14}
    assert h2 == {0: 6, 1: 2}

    # 3-tier mapping (<= 0.4*tau=0.16 -> 10, <= 0.75*tau=0.30 -> 6, else -> 2)
    _, h3 = resolve_per_ref_aging_params(
        dec3,
        OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=4,
            tau_reuse=0.40,
            handoff_age_by_tier=(10, 6, 2),
            reuse_start_cross=10,
        ),
        3,
    )
    assert h3 == {0: 10, 1: 6, 2: 2}

    # Missing score fallback & tau_reuse <= 0 fallback -> tiers[-1] and base_s0
    dec_missing = _make_decision(scores={0: 0.10}, reuse_refs=(0, 1))
    sm, hm = resolve_per_ref_aging_params(
        dec_missing,
        OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=4,
            tau_reuse=0.40,
            handoff_age_by_tier=(9, 3),
            tiered_start_steps=(8, 14),
        ),
        2,
    )
    assert sm == {0: 8, 1: 14}
    assert hm == {0: 9, 1: 3}

    s_neg, h_neg = resolve_per_ref_aging_params(
        dec2,
        OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=4,
            tau_reuse=0.0,
            handoff_age_by_tier=(9, 3),
            tiered_start_steps=(8, 14),
        ),
        2,
    )
    assert s_neg == {0: 14, 1: 14}
    assert h_neg == {0: 3, 1: 3}

    # Mutators apply distinct per-ref start_s_k and h_k on both Qwen & OmniGen2
    tiered_cfg_q = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        tau_reuse=0.40,
        tier_low_ratio=0.5,
        handoff_age_by_tier=(6, 2),
        tiered_start_steps=(10, 14),
    )
    q_mut = mutate_qwen_schedule_from_decision(build_qwen_schedule("Native", 2, steps=20, branches=2), dec2, tiered_cfg_q)
    # Ref 0: start=10, h=6 -> 10..15 within(9), 16..19 cross
    assert all(q_mut.actions[s][0][0] == "within" and q_mut.origins[s][0][0] == 9 for s in range(10, 16))
    assert all(q_mut.actions[s][0][0] == "cross" for s in range(16, 20))
    # Ref 1: start=14, h=2 -> 10..13 fresh, 14..15 within(13), 16..19 cross
    assert all(q_mut.actions[s][0][1] == "fresh" for s in range(10, 14))
    assert all(q_mut.actions[s][0][1] == "within" and q_mut.origins[s][0][1] == 13 for s in range(14, 16))
    assert all(q_mut.actions[s][0][1] == "cross" for s in range(16, 20))

    tiered_cfg_o = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=4,
        tau_reuse=0.40,
        tier_low_ratio=0.5,
        handoff_age_by_tier=(6, 2),
        tiered_start_steps=(10, 14),
    )
    o_mut = mutate_omnigen2_schedule_from_decision(build_omnigen2_schedule("Native", 2, steps=20, branches=2), dec2, tiered_cfg_o)
    assert all(o_mut.actions[s][0][0] == "within" and o_mut.origins[s][0][0] == 9 for s in range(10, 16))
    assert all(o_mut.actions[s][0][1] == "fresh" for s in range(10, 14))
    assert all(o_mut.actions[s][0][1] == "within" and o_mut.origins[s][0][1] == 13 for s in range(14, 16))


# ---------------------------------------------------------------------------
# 4. FLUX.2 s0=1 guard & noisy_skip_blocks action audit tests
# ---------------------------------------------------------------------------


def _build_tiny_flux2_pipe_cpu() -> tuple[Any, list[Image.Image]]:
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

    torch.manual_seed(31)
    mf = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=1,
        num_single_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_guidance_channels=16,
        mlp_ratio=2.0,
        axes_dims_rope=(4, 4, 4, 4),
        guidance_embeds=False,
    )
    mf.eval()
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)

    class _StubImgProc:
        def check_image_input(self, img: Image.Image) -> None:
            del img

        def preprocess(self, img: Image.Image, height: int, width: int, resize_mode: str = "crop") -> torch.Tensor:
            del resize_mode
            return torch.from_numpy(np.asarray(img.resize((width, height))).copy()).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0

        def postprocess(self, x: torch.Tensor, output_type: str = "pil") -> list[Image.Image]:
            del output_type
            arr = ((x[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            return [Image.fromarray(arr).convert("RGB")]

    class _StubVAE:
        dtype = torch.float32
        config = SimpleNamespace(batch_norm_eps=1e-5)
        bn = SimpleNamespace(
            running_mean=torch.zeros(16, dtype=torch.float32),
            running_var=torch.ones(16, dtype=torch.float32),
        )

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del return_dict
            return (F.interpolate(z[:, :3].float(), scale_factor=16, mode="nearest"),)

    class _StubFlux2Pipe:
        _execution_device = torch.device("cpu")
        vae_scale_factor = 8
        transformer = mf
        scheduler = sched
        image_processor = _StubImgProc()
        vae = _StubVAE()

        def _encode_vae_image(self, image: torch.Tensor, generator: Any) -> torch.Tensor:
            del generator
            return F.avg_pool2d(image, kernel_size=16, stride=16).repeat(1, 6, 1, 1)[:, :16]

        @staticmethod
        def _pack_latents(lat: torch.Tensor) -> torch.Tensor:
            b, c, h, w = lat.shape
            return lat.permute(0, 2, 3, 1).reshape(b, h * w, c)

        @staticmethod
        def _unpack_latents_with_ids(latents: torch.Tensor, latent_ids: torch.Tensor) -> torch.Tensor:
            del latent_ids
            b, n, c = latents.shape
            s = int(round(n**0.5))
            return latents.reshape(b, s, s, c).permute(0, 3, 1, 2)

        @staticmethod
        def _unpatchify_latents(x: torch.Tensor) -> torch.Tensor:
            return x

        def encode_prompt(self, *, prompt: str, device: Any, num_images_per_prompt: int, max_sequence_length: int, text_encoder_out_layers: Any):
            del prompt, num_images_per_prompt, max_sequence_length, text_encoder_out_layers
            txt = torch.ones((1, 3, 16), device=device, dtype=torch.float32)
            tids = torch.zeros((1, 3, 4), device=device, dtype=torch.long)
            return txt, tids

        def prepare_latents(self, *, batch_size: int, num_latents_channels: int, height: int, width: int, dtype: Any, device: Any, generator: Any, latents: Any):
            del num_latents_channels, latents
            lh, lw = height // 16, width // 16
            x = torch.randn((batch_size, lh * lw, 16), generator=generator, dtype=dtype, device=device)
            ids = torch.cartesian_prod(torch.tensor([0]), torch.arange(lh), torch.arange(lw), torch.tensor([0])).unsqueeze(0).to(device)
            return x, ids

    imgs = [Image.new("RGB", (64, 64), (200, 50, 50)), Image.new("RGB", (64, 64), (50, 200, 50))]
    return _StubFlux2Pipe(), imgs


def test_flux2_s0_1_guard_and_noisy_skip_audit() -> None:
    hashes = ["h0", "h1"]
    plans = {0: SCARefPlan(ref_idx=0, ref_sha256="h0"), 1: SCARefPlan(ref_idx=1, ref_sha256="h1")}
    dec = _make_decision(reuse_refs=(0,), fresh_refs=(1,))

    with pytest.raises(ValueError, match="reuse_start_cross=1"):
        mutate_flux2_plans_from_decision(
            dict(plans),
            hashes,
            dec,
            OnlineSelectorConfig(model="flux2", mode="cross", probe_step=1, reuse_start_cross=1),
            num_inference_steps=4,
        )

    with pytest.raises(ValueError, match="tiered_start_steps"):
        mutate_flux2_plans_from_decision(
            dict(plans),
            hashes,
            dec,
            OnlineSelectorConfig(model="flux2", mode="cross", probe_step=1, reuse_start_cross=2, tiered_start_steps=(1, 2)),
            num_inference_steps=4,
        )

    # Probe0-s1 passes
    p_ok = dict(plans)
    mutate_flux2_plans_from_decision(
        p_ok,
        hashes,
        dec,
        OnlineSelectorConfig(model="flux2", mode="cross", probe_step=0, reuse_start_cross=1),
        num_inference_steps=4,
    )
    assert p_ok[0].reuse_steps == [1, 2, 3]
    assert p_ok[1].reuse_steps == []

    # Runtime noisy_skip_blocks action audit tests on CPU
    pipe, imgs = _build_tiny_flux2_pipe_cpu()
    c1 = Flux2C1Cache()
    cap = run_flux2_request(
        pipe,
        images=imgs,
        image_hashes=hashes,
        prompt="cap",
        height=64,
        width=64,
        num_inference_steps=4,
        seed=0,
        use_c1_cache=True,
        c1_cache=c1,
        capture_steps=(1, 2, 3),
        capture_dtype="bf16",
    )
    bank = cap["capture_bank"]
    partial_plans = {
        0: SCARefPlan(ref_idx=0, ref_sha256="h0", reuse_steps=(1, 2, 3), source_round=0),
        1: SCARefPlan(ref_idx=1, ref_sha256="h1", reuse_steps=()),
    }

    # Blocked by active ref 1 -> whole_block_when_no_active_refs must raise RuntimeError when asserted
    with pytest.raises(RuntimeError, match="assert_noisy_skip_executed failed"):
        run_flux2_request(
            pipe,
            images=imgs,
            image_hashes=hashes,
            prompt="edit",
            height=64,
            width=64,
            num_inference_steps=4,
            seed=1,
            use_c1_cache=True,
            c1_cache=c1,
            plans=partial_plans,
            supply_mode="sync_h2d_bf16",
            cross_bank=bank,
            noisy_skip_blocks=(0, 1),
            noisy_reuse_steps=(3,),
            record_noisy_delta_step=2,
            noisy_skip_mode="whole_block_when_no_active_refs",
            assert_noisy_skip_executed=True,
        )

    # sliced_noisy_delta succeeds even with active ref 1
    res_sliced = run_flux2_request(
        pipe,
        images=imgs,
        image_hashes=hashes,
        prompt="edit",
        height=64,
        width=64,
        num_inference_steps=4,
        seed=1,
        use_c1_cache=True,
        c1_cache=c1,
        plans=partial_plans,
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        noisy_skip_blocks=(0, 1),
        noisy_reuse_steps=(3,),
        record_noisy_delta_step=2,
        noisy_skip_mode="sliced_noisy_delta",
        assert_noisy_skip_executed=True,
    )
    assert res_sliced["noisy_skip_audit"]["quality_sim_sliced_delta_count"] == 2
    assert res_sliced["noisy_skip_audit"]["executed_block_skips"] == 0
    assert res_sliced["noisy_skip_audit"]["executed_sliced_delta_skips"] == 0
    assert res_sliced["noisy_skip_audit"]["compute_skip_executed"] is False
    assert res_sliced["action_audit"]["n_noisy_skipped_blocks"] == 0
    assert res_sliced["action_audit"]["quality_sim_sliced_delta_count"] == 2

    # single_ffn_only via WholeSiteNoisyFFNController executes FFN skips cleanly
    nctrl = WholeSiteNoisyFFNController(
        WholeSiteNoisyFFNConfig(
            enabled=True,
            layer_groups=((0, 1),),
            obs_steps=(2,),
            skip_sites=frozenset({(3, 0, 0)}),
            alpha=0.0,
            mode="single_ffn_only",
            start_step=3,
        )
    )
    res_ffn = run_flux2_request(
        pipe,
        images=imgs,
        image_hashes=hashes,
        prompt="edit",
        height=64,
        width=64,
        num_inference_steps=4,
        seed=1,
        use_c1_cache=True,
        c1_cache=c1,
        plans=partial_plans,
        supply_mode="sync_h2d_bf16",
        cross_bank=bank,
        noisy_skip_blocks=(0, 1),
        noisy_reuse_steps=(3,),
        noisy_skip_mode="single_ffn_only",
        noisy_ffn_ctrl=nctrl,
        assert_noisy_skip_executed=True,
    )
    assert res_ffn["noisy_skip_audit"]["executed_ffn_skips"] == 2
    assert res_ffn["noisy_skip_audit"]["omitted_ffn_macs"] > 0
    assert res_ffn["noisy_skip_audit"]["compute_skip_executed"] is True
    assert res_ffn["action_audit"]["n_noisy_skipped_sites"] == 1
    assert res_ffn["action_audit"]["n_noisy_skipped_blocks"] == 0


# ---------------------------------------------------------------------------
# 5. WholeSiteNoisyFFNController (N1) & LateCFGExtrapolationState (N3) tests
# ---------------------------------------------------------------------------


def test_whole_site_noisy_ffn_controller_math_profiler_and_audit() -> None:
    groups = default_layer_groups(6, n_groups=3)
    assert groups == ((0, 1), (2, 3), (4, 5))
    assert build_obs_steps(10, start_step=4, interval=3) == (3, 4, 7)

    # Exact single-anchor (alpha=0.0) vs damped dual-anchor (alpha=0.5) + ratio clamping [-2, 2]
    f_old = torch.tensor([[[1.0, 2.0]]], dtype=torch.float32)
    f_last = torch.tensor([[[3.0, 6.0]]], dtype=torch.float32)

    ctrl_a0 = WholeSiteNoisyFFNController(
        WholeSiteNoisyFFNConfig(
            enabled=True,
            layer_groups=groups,
            obs_steps=(3, 4),
            skip_sites=frozenset({(5, 0, 0)}),
            alpha=0.0,
            start_step=4,
        )
    )
    ctrl_a0.record_anchor(0, 0, 0.8, f_old)
    ctrl_a0.record_anchor(0, 0, 0.6, f_last)
    pred0 = ctrl_a0.reconstruct(0, 0, 0.4, whole_mlp_bypassed=True, n_rows=8, ffn_row_macs=100, step_idx=5)
    assert torch.allclose(pred0, f_last)
    assert ctrl_a0.executed_whole_mlp_skips == 1
    assert ctrl_a0.executed_noisy_slice_skips == 0
    assert ctrl_a0.omitted_ffn_macs == 800

    ctrl_a5 = WholeSiteNoisyFFNController(
        WholeSiteNoisyFFNConfig(
            enabled=True,
            layer_groups=groups,
            obs_steps=(3, 4),
            skip_sites=frozenset({(5, 0, 0)}),
            alpha=0.5,
            start_step=4,
        )
    )
    ctrl_a5.record_anchor(0, 0, 0.8, f_old)
    ctrl_a5.record_anchor(0, 0, 0.6, f_last)
    # sigma=0.5 -> raw ratio = (0.5 - 0.6)/(0.6 - 0.8) = 0.5 -> f_last + 0.5 * 0.5 * (f_last - f_old)
    pred_mid = ctrl_a5.predict(0, 0, 0.5)
    assert torch.allclose(pred_mid, f_last + 0.25 * (f_last - f_old))
    # Positive clamp (+2.0): sigma=0.0 -> raw ratio=3.0 -> clamped to 2.0
    assert torch.allclose(ctrl_a5.predict(0, 0, 0.0), f_last + 0.5 * 2.0 * (f_last - f_old))
    # Negative clamp (-2.0): sigma=1.2 -> raw ratio=-3.0 -> clamped to -2.0
    assert torch.allclose(ctrl_a5.predict(0, 0, 1.2), f_last + 0.5 * (-2.0) * (f_last - f_old))

    pred_slice = ctrl_a5.reconstruct(0, 0, 0.5, whole_mlp_bypassed=False, n_rows=4, ffn_row_macs=50, step_idx=5)
    assert torch.allclose(pred_slice, pred_mid)
    assert ctrl_a5.executed_noisy_slice_skips == 1
    assert ctrl_a5.executed_whole_mlp_skips == 0

    # Zero-execution assertion guard
    ctrl_unexecuted = WholeSiteNoisyFFNController(
        WholeSiteNoisyFFNConfig(
            enabled=True,
            layer_groups=groups,
            obs_steps=(3,),
            skip_sites=frozenset({(5, 0, 0)}),
            alpha=0.0,
            start_step=4,
        )
    )
    with pytest.raises(RuntimeError, match="executed_total_skips == 0"):
        ctrl_unexecuted.assert_executed_if_configured()
    ctrl_a0.assert_executed_if_configured()

    # Per-model sensitivity profiler produces independent site rankings (forward vs reversed layer errors)
    def _run_profile(err_by_group: tuple[float, float, float]) -> frozenset[tuple[int, int, int]]:
        prof = WholeSiteNoisyFFNController(
            WholeSiteNoisyFFNConfig(enabled=True, layer_groups=groups, obs_steps=(), alpha=0.0, start_step=2),
            profiling=True,
        )
        base = torch.ones((1, 4, 4), dtype=torch.float32)
        for l_i in range(6):
            g_i = prof.layer_to_group(l_i)
            assert g_i is not None
            prof.profile_observe(1, 0, l_i, 0.9, base)
            prof.profile_observe(2, 0, l_i, 0.8, base * (1.0 + err_by_group[g_i]))
        plan = build_whole_site_skip_plan(
            prof.get_profile_sensitivity(),
            num_steps=3,
            branches=1,
            layer_groups=groups,
            obs_steps=(1,),
            start_step=2,
            skip_fraction=1.0 / 3.0,
            alpha=0.0,
        )
        return plan.skip_sites

    sites_fwd = _run_profile((0.01, 0.20, 0.50))
    sites_rev = _run_profile((0.50, 0.20, 0.01))
    assert sites_fwd == frozenset({(2, 0, 0)})
    assert sites_rev == frozenset({(2, 0, 2)})


def test_late_cfg_n3_math_and_omnigen2_3branch_mac_accounting() -> None:
    # Unit math check
    st = LateCFGExtrapolationState(LateCFGExtrapolationConfig(enabled=True, last_k_steps=2, omnigen2_skip_mode="both_uncond"))
    pos0 = torch.tensor([1.0, 2.0])
    neg0 = torch.tensor([0.2, 0.4])
    unc0 = torch.tensor([-0.5, 0.1])
    assert st.should_skip_step(1, 4) is False
    st.record_velocities(pos0, neg=neg0, full_uncond=unc0)
    assert st.should_skip_step(1, 4) is False
    assert st.should_skip_step(2, 4) is True
    pos2 = torch.tensor([1.5, 2.5])
    assert torch.allclose(st.extrapolate_neg(pos2, step_idx=2, branch_name="img_uncond", omitted_macs=10), pos2 - (pos0 - neg0))
    assert torch.allclose(st.extrapolate_full_uncond(pos2, step_idx=2, branch_name="full_uncond", omitted_macs=7), pos2 - (pos0 - unc0))
    assert st.audit_dict()["executed_skipped_calls"] == 2
    assert st.audit_dict()["skipped_branch_names"] == ["img_uncond", "full_uncond"]
    assert st.audit_dict()["omitted_macs"] == 17
    st.assert_executed_if_configured()

    unexec = LateCFGExtrapolationState(LateCFGExtrapolationConfig(enabled=True, last_k_steps=2))
    with pytest.raises(RuntimeError, match="executed_skipped_calls == 0"):
        unexec.assert_executed_if_configured()

    # OmniGen2 3-branch runtime comparison: none vs img_uncond_only vs both_uncond
    rt, imgs, _ = _build_tiny_fake_omnigen2_runtime_cpu()
    sched = build_omnigen2_schedule("Native", 2, steps=4)
    _, _, st_base = rt.generate(
        imgs, "test", image_hashes=["h0", "h1"], schedule=sched, num_inference_steps=4, seed=5
    )
    _, _, st_img_only = rt.generate(
        imgs,
        "test",
        image_hashes=["h0", "h1"],
        schedule=sched,
        num_inference_steps=4,
        late_cfg_cfg=LateCFGExtrapolationConfig(enabled=True, last_k_steps=2, omnigen2_skip_mode="img_uncond_only"),
        seed=5,
    )
    _, _, st_both = rt.generate(
        imgs,
        "test",
        image_hashes=["h0", "h1"],
        schedule=sched,
        num_inference_steps=4,
        late_cfg_cfg=LateCFGExtrapolationConfig(enabled=True, last_k_steps=2, omnigen2_skip_mode="both_uncond"),
        seed=5,
    )

    aa_img = st_img_only["action_audit"]["late_cfg_audit"]
    aa_both = st_both["action_audit"]["late_cfg_audit"]
    assert aa_img["executed_skipped_calls"] == 2
    assert aa_img["skipped_branch_names"] == ["img_uncond"]
    assert aa_both["executed_skipped_calls"] == 4
    assert aa_both["skipped_branch_names"] == ["img_uncond", "full_uncond"]
    assert aa_both["omitted_macs"] > aa_img["omitted_macs"] > 0
    assert st_base["theoretical_native_macs"] == st_img_only["theoretical_native_macs"] == st_both["theoretical_native_macs"]
    assert st_base["theoretical_method_macs"] - aa_img["omitted_macs"] == st_img_only["theoretical_method_macs"]
    assert st_base["theoretical_method_macs"] - aa_both["omitted_macs"] == st_both["theoretical_method_macs"]


# ---------------------------------------------------------------------------
# 6. fallback_reason & offline diagnostics tests
# ---------------------------------------------------------------------------


def test_all_fallback_reasons_and_offline_diagnostics() -> None:
    cfg_q = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        tau_reuse=0.28,
        tau_fallback=0.55,
        min_reuse_count=2,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="late25",
    )

    # 1. none
    d_none = decide_per_ref_action({0: 0.05, 1: 0.05}, cfg_q)
    assert d_none.fallback_mode == "none" and d_none.fallback_reason == "none"

    # 2. missing_bank
    d_missing = decide_per_ref_action({}, cfg_q)
    assert d_missing.fallback_mode == "full_fresh" and d_missing.fallback_reason == "missing_bank"

    # 3. no_reusable_refs
    d_noreuse = decide_per_ref_action({0: 999.0, 1: 999.0}, cfg_q)
    assert d_noreuse.fallback_mode == "full_fresh" and d_noreuse.fallback_reason == "no_reusable_refs"

    # 4. drift_tau_fallback
    d_drift = decide_per_ref_action({0: 0.60, 1: 0.70}, cfg_q)
    assert d_drift.fallback_mode == "late25" and d_drift.fallback_reason == "drift_tau_fallback"

    # 5. top1_hetero_guard_min_count (both <= 0.28, hetero=2.5 >= 1.20, max=0.25 > 0.65*0.28=0.182 -> drops top1 -> 1 < 2)
    d_top1 = decide_per_ref_action({0: 0.10, 1: 0.25}, cfg_q)
    assert d_top1.fallback_mode == "late25" and d_top1.fallback_reason == "top1_hetero_guard_min_count"

    # 6. tau_reuse_min_count (0.35 > tau_reuse=0.28, <= tau_fallback=0.55)
    d_taur = decide_per_ref_action({0: 0.35, 1: 0.40}, cfg_q)
    assert d_taur.fallback_mode == "late25" and d_taur.fallback_reason == "tau_reuse_min_count"

    # 7. structural_guard_full_fresh (drop_ref forces full_fresh from normal decision)
    g_drop = evaluate_structural_guard(
        n_refs=1,
        current_hashes=["h0"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64],
        bank_ref_sha_by_k={0: "h0", 1: "h1"},
        bank_source_ref_hashes=["h0", "h1"],
        policy="slot_and_drop",
    )
    d_sg_ff = apply_structural_guard_to_decision(d_none, g_drop, "cross")
    assert d_sg_ff.fallback_mode == "full_fresh" and d_sg_ff.fallback_reason == "structural_guard_full_fresh"

    # 8. structural_guard_late25 (when upstream decision had fallback_mode="late25" with empty/none reason)
    g_ok = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["h0", "h1"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "h0", 1: "h1"},
        bank_source_ref_hashes=["h0", "h1"],
        policy="slot_and_drop",
    )
    d_l25_unlabelled = _make_decision(scores={0: 0.4, 1: 0.4}, reuse_refs=(0, 1), fallback_mode="late25", fallback_reason="none")
    d_sg_l25 = apply_structural_guard_to_decision(d_l25_unlabelled, g_ok, "cross")
    assert d_sg_l25.fallback_mode == "late25" and d_sg_l25.fallback_reason == "structural_guard_late25"

    # Diagnose from recorded reasons + replayed scores + unknown
    rows = [
        {"eval_id": "r0", "arm": "A", "fallback_mode": "none", "fallback_reason": "none"},
        {"eval_id": "r1", "arm": "A", "fallback_mode": "full_fresh", "online_decision": {"fallback_reason": "structural_guard_full_fresh"}},
        {"eval_id": "r2", "arm": "A", "fallback_mode": "late25", "per_ref_scores": {0: 0.10, 1: 0.25}},
        {"eval_id": "r3", "arm": "A", "fallback_mode": "late25", "online_decision": {"per_ref_scores": {"0": 0.60, "1": 0.70}}},
        {"eval_id": "r4", "arm": "A", "fallback_mode": "none"},
    ]
    diag = diagnose_fallback_reasons_from_rows(rows, cfg_q)
    assert diag["total_rows"] == 5
    assert diag["fallback_rows"] == 3
    assert diag["source_counts"] == {"recorded": 2, "replayed": 2, "unknown": 1}
    assert diag["by_reason"] == {
        "none": 1,
        "structural_guard_full_fresh": 1,
        "top1_hetero_guard_min_count": 1,
        "drift_tau_fallback": 1,
        "unknown": 1,
    }


# ---------------------------------------------------------------------------
# 7. Absolute CLIP schema, h11_expanded_scan helpers, & Summarizer hardening
# ---------------------------------------------------------------------------


def test_record_eval_row_and_annotate_aging_row_clip_and_audit() -> None:
    class _FakeClipMetric(OfflineClipImageMetric):
        def __init__(self) -> None:
            self.available = True
            self._model = True
            self._processor = True

        def __call__(self, img_a: Image.Image, img_b: Image.Image) -> float:
            del img_a, img_b
            return 0.92

        def text_image_sim(self, img: Image.Image, prompt: str) -> float:
            del prompt
            return 0.31 if np.asarray(img).mean() < 110 else 0.29

        def per_ref_subject_sims(self, cand: Image.Image, refs: list[Image.Image]) -> list[float]:
            del refs
            return [0.85, 0.72] if np.asarray(cand).mean() < 110 else [0.80, 0.68]

    nat_im = Image.new("RGB", (16, 16), (100, 100, 100))
    cand_im = Image.new("RGB", (16, 16), (120, 120, 120))
    imgs = [Image.new("RGB", (16, 16), (50, 50, 50)), Image.new("RGB", (16, 16), (60, 60, 60))]
    lp_m = OfflineLpipsMetric(enabled=False)
    cl_m = _FakeClipMetric()
    cand_st = {
        "timings": {"total_request_s": 8.0, "denoise_s": 6.0},
        "theoretical_macs_speedup": 1.35,
        "online_decision": {"reuse_refs": [0], "fallback_mode": "none", "fallback_reason": "none"},
        "action_audit": {
            "n_fresh_steps": 10,
            "n_within_steps": 6,
            "n_cross_steps": 12,
            "n_refresh_steps": 1,
            "n_noisy_skipped_sites": 4,
            "n_noisy_skipped_blocks": 2,
            "n_late_cfg_skipped_steps": 3,
        },
        "h2d_bytes": 4 * 1024 * 1024,
    }
    rows: list[dict[str, Any]] = []
    row = _record_eval_row(
        rows=rows,
        eval_id="c0_r1",
        case={"id": "c0", "task_type": "multi_object"},
        imgs=imgs,
        prompt="p",
        ev_seed=1,
        arm_lbl="Online-Test",
        nat_im=nat_im,
        nat_tot=10.0,
        nat_den=8.0,
        nat_ct=0.31,
        nat_ci=[0.85, 0.72],
        cand_im=cand_im,
        cand_st=cand_st,
        lpips_m=lp_m,
        clip_m=cl_m,
        round_idx=1,
    )
    for k in (
        "clip_t_native",
        "clip_t_cand",
        "mean_ref_clip_i_native",
        "mean_ref_clip_i_cand",
        "min_ref_clip_i_native",
        "min_ref_clip_i_cand",
        "clip_sim_to_native",
        "fallback_reason",
        "action_audit",
    ):
        assert k in row and row[k] is not None
    assert row["n_fresh_steps"] == 10
    assert row["n_within_steps"] == 6
    assert row["n_cross_steps"] == 12
    assert row["n_refresh_steps"] == 1
    assert row["n_noisy_skipped_sites"] == 4
    assert row["n_noisy_skipped_blocks"] == 2
    assert row["n_late_cfg_skipped_steps"] == 3

    legacy_row: dict[str, Any] = {"eval_id": "c0_r1", "arm": "Legacy"}
    _annotate_aging_row(
        legacy_row,
        model_key="qwen",
        h_cal=6,
        nat_tot=10.0,
        nat_den=8.0,
        cand_st=cand_st,
        cross_calls_needed=10,
        full_cross_calls=26,
        bank_int8_mib=128.0,
    )
    for k in (
        "clip_t_native",
        "clip_t_cand",
        "mean_ref_clip_i_native",
        "mean_ref_clip_i_cand",
        "min_ref_clip_i_native",
        "min_ref_clip_i_cand",
        "clip_sim_to_native",
    ):
        assert k in legacy_row and legacy_row[k] is None
    assert legacy_row["fallback_reason"] == "none"
    assert legacy_row["n_refresh_steps"] == 1


def test_h11_pure_python_helpers() -> None:
    assert parse_h11_blocks(None) == ("A", "B", "C", "D")
    assert parse_h11_blocks("c, a") == ("A", "C")
    with pytest.raises(ValueError):
        parse_h11_blocks("A,Z")

    assert parse_h11_models("omni, ql, flux") == ("omnigen2", "qwen_lightning8", "flux2")
    assert parse_h11_models("all") == ("qwen", "omnigen2", "qwen_lightning8", "flux2")
    with pytest.raises(ValueError):
        parse_h11_models("unknown_model")

    block_a_rows = [
        {"s0": 4, "arm": "Online-Probe4", "lpips": 0.056, "e2e_speedup": 1.45},
        {"s0": 8, "arm": "Online-Probe7", "lpips": 0.044, "e2e_speedup": 1.35},
        {"s0": 11, "arm": "Online-Probe10", "lpips": 0.031, "e2e_speedup": 1.25},
    ]
    assert select_block_b_anchors(block_a_rows, base_s0=14, valid_early_s0s=(4, 8, 11)) == (8, 11, 14)

    assert enforce_honest_operating_point_label("Expanded-Safe", 0.038) == "Expanded-Safe"
    assert enforce_honest_operating_point_label("Expanded-Safe", 0.045) == "Expanded-Fast"
    assert enforce_honest_operating_point_label("Expanded-Safe", 0.055) == "Expanded-Aggressive-OverCap"
    assert enforce_honest_operating_point_label("Expanded-Fast", 0.048) == "Expanded-Fast"
    assert enforce_honest_operating_point_label("Expanded-Fast", 0.055) == "Expanded-Aggressive-OverCap"

    assert compute_non_additive_lpips_interaction(0.048, 0.035, 0.032, 0.025) == pytest.approx(0.006, abs=1e-9)

    fake_rows = [
        {"eval_id": "c1_r1", "case_id": "c1", "arm": "ArmA", "lpips": 0.020, "e2e_speedup": 1.35, "resolution": 512},
        {"eval_id": "c2_r1", "case_id": "c2", "arm": "ArmA", "lpips": 0.065, "e2e_speedup": 1.20, "resolution": 512},
        {"eval_id": "c3_1024", "case_id": "c3", "arm": "ArmA", "lpips": 0.030, "e2e_speedup": 1.30, "resolution": 1024},
        {"eval_id": "c4_swap", "case_id": "c4_swap", "arm": "ArmA", "lpips": 0.040, "e2e_speedup": 1.15, "is_swap": True},
    ]
    buckets = select_visual_audit_buckets(fake_rows, max_per_bucket=2)
    assert buckets["wins"][0]["eval_id"] == "c1_r1"
    assert buckets["worst_lpips_failures"][0]["eval_id"] == "c2_r1"
    assert {r["eval_id"] for r in buckets["1024_and_swap"]} == {"c3_1024", "c4_swap"}

    cal_rows = [
        {"eval_id": "c1", "case_id": "c1", "arm": "Native", "lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": "c1", "case_id": "c1", "arm": "Probe-LateCFG-4", "is_probe_only": True, "lpips": 0.01, "e2e_speedup": 1.5, "mac_speedup": 1.5, "arm_spec": {"kind": "online_cond"}},
        {"eval_id": "c1", "case_id": "c1", "block": "B", "arm": "Cond-s11", "lpips": 0.032, "e2e_speedup": 1.28, "mac_speedup": 1.30, "arm_spec": {"kind": "online_cond", "id": 1}},
        {"eval_id": "c1", "case_id": "c1", "block": "D", "arm": "Joint-Fast", "lpips": 0.046, "e2e_speedup": 1.45, "mac_speedup": 1.50, "arm_spec": {"kind": "online_cond", "id": 2}},
        {"eval_id": "c1", "case_id": "c1", "block": "C", "arm": "Cond-Control", "lpips": 0.038, "e2e_speedup": 1.24, "mac_speedup": 1.25, "arm_spec": {"kind": "online_cond", "id": 3}},
    ]
    cands = select_val_candidates_from_cal_scan(cal_rows, model="qwen")
    assert len(cands) == 3
    assert cands[0]["target_label"] == "Expanded-Safe" and cands[0]["source_arm"] == "Cond-s11"
    assert cands[1]["target_label"] == "Expanded-Fast" and cands[1]["source_arm"] == "Joint-Fast"
    assert cands[2]["target_label"] == "Cond-Only-Control" and cands[2]["source_arm"] == "Cond-Control"


def test_summarizer_hardening_clip_s2_s10_extra_dirs_and_h11_report(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    extra = tmp_path / "extra"
    primary.mkdir()
    extra.mkdir()

    def _write_shard(root: Path, sid: str, obj: dict[str, Any]) -> None:
        sd = root / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", **obj}), encoding="utf-8")

    # Legacy Qwen shard WITHOUT absolute CLIP fields (must remain None / "—" — NEVER fabricated)
    # Also introduce a deliberate (case_id, round_idx, seed) mismatch on eval_id="c1_r1" for Table S2!
    _write_shard(
        primary,
        "H6Q_f36_ortho_a",
        {
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "category": "multi_object", "k_refs": 2, "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "total_request_s": 20.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-FullSystem", "psnr": 28.0, "mse": 0.00158, "lpips": 0.040, "total_request_s": 16.0, "e2e_speedup": 1.25, "mac_speedup": 1.25},
                {"eval_id": "c1_r1", "case_id": "c1_WRONG", "round_idx": 1, "seed": 99, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-FullSystem", "psnr": 28.0, "mse": 0.00158, "lpips": 0.040, "total_request_s": 16.0, "e2e_speedup": 1.25, "mac_speedup": 1.25},
            ]
        },
    )
    # H10A_Q_a in BOTH primary and extra -> primary must win on conflict; extra has unique H10A_F
    _write_shard(
        primary,
        "H10A_Q_a",
        {
            "model": "qwen-2509",
            "handoff_age": 6,
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-Aging", "psnr": 30.0, "mse": 0.001, "lpips": 0.028, "total_request_s": 15.0, "native_total_request_s": 20.0, "e2e_speedup": 1.3333, "mac_speedup": 1.25, "handoff_age": 6, "h2d_mib": 7000.0, "h2d_wait_ms": 50.0, "cross_ram_saving_pct": 55.0, "bank_int8_mib": 2400.0},
                {"eval_id": "c1_r1", "case_id": "c1", "round_idx": 1, "seed": 1, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-Aging", "psnr": 30.0, "mse": 0.001, "lpips": 0.029, "total_request_s": 15.0, "native_total_request_s": 20.0, "e2e_speedup": 1.3333, "mac_speedup": 1.25, "handoff_age": 6, "h2d_mib": 7000.0, "h2d_wait_ms": 50.0, "cross_ram_saving_pct": 55.0, "bank_int8_mib": 2400.0},
            ],
        },
    )
    _write_shard(
        extra,
        "H10A_Q_a",
        {
            "model": "qwen-2509",
            "handoff_age": 999,
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Online-PerRef-Aging", "lpips": 0.999, "total_request_s": 999.0, "e2e_speedup": 0.01, "mac_speedup": 0.01},
            ],
        },
    )
    _write_shard(
        extra,
        "H10A_F",
        {
            "model": "flux2-klein-4b",
            "handoff_age": 1,
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-Aging", "psnr": 28.0, "mse": 0.0015, "lpips": 0.025, "total_request_s": 0.5, "native_total_request_s": 1.0, "e2e_speedup": 2.0, "mac_speedup": 1.3, "handoff_age": 1, "h2d_mib": 300.0, "h2d_wait_ms": 0.5, "cross_ram_saving_pct": 50.0, "bank_int8_mib": 300.0},
            ],
        },
    )

    # H11 shards using REAL shard IDs + cal12_all_arms_json cross-machine fallback
    cal_scan_dir = primary / "H11Q_cal_scan"
    cal_scan_dir.mkdir(parents=True, exist_ok=True)
    cal_arms_payload = [
        {
            "eval_id": "c0_r1", "case_id": "c0", "block": "A", "arm": "Probe-s8",
            "lpips": 0.035, "psnr": 30.1, "mse": 0.001, "e2e_speedup": 1.30, "mac_speedup": 1.32,
            "n_fresh_steps": 8, "n_within_steps": 6, "n_cross_steps": 14, "n_refresh_steps": 0,
            "h2d_bytes": 1024 * 1024, "bank_ram_bytes": 2048 * 1024, "fallback_reason": "none",
        },
        {
            "eval_id": "c0_r1", "case_id": "c0", "block": "D", "arm": "Joint-N1",
            "lpips": 0.044, "psnr": 29.0, "mse": 0.00125, "e2e_speedup": 1.42, "mac_speedup": 1.45,
            "n_fresh_steps": 8, "n_within_steps": 6, "n_cross_steps": 14, "n_refresh_steps": 0,
            "n_noisy_skipped_sites": 5, "fallback_reason": "none",
        },
    ]
    (cal_scan_dir / "cal12_all_arms.json").write_text(json.dumps(cal_arms_payload), encoding="utf-8")
    _write_shard(
        primary,
        "H11Q_cal_scan",
        {
            "model": "qwen-2509",
            "cal12_all_arms_json": "/nonexistent/h20_path/H11Q_cal_scan/cal12_all_arms.json",
            "arm_summaries": [],
        },
    )
    _write_shard(
        primary,
        "H11Q_val_gate",
        {
            "model": "qwen-2509",
            "rows": [
                {"eval_id": "v0_p1", "case_id": "v0", "category": "multi_object", "arm": "Expanded-Safe-Downgraded", "target_tier": "Safe", "lpips": 0.045, "psnr": 29.0, "mse": 0.0012, "e2e_speedup": 1.35, "mac_speedup": 1.35},
                {"eval_id": "v0_p1", "case_id": "v0", "category": "multi_object", "arm": "Expanded-Safe-OverCap", "target_tier": "Safe", "lpips": 0.056, "psnr": 27.5, "mse": 0.0018, "e2e_speedup": 1.40, "mac_speedup": 1.40},
                {"eval_id": "v0_p1", "case_id": "v0", "category": "multi_object", "arm": "Expanded-Fast-OverCap", "target_tier": "Fast", "lpips": 0.055, "psnr": 27.8, "mse": 0.0017, "e2e_speedup": 1.45, "mac_speedup": 1.45},
            ],
        },
    )

    extra_snapshot = (extra / "H10A_Q_a" / "result.json").read_text(encoding="utf-8")
    out = summarize_v2_run_directory(primary, extra_run_dirs=[extra])

    # Extra dir was strictly read-only
    assert (extra / "H10A_Q_a" / "result.json").read_text(encoding="utf-8") == extra_snapshot
    assert not (extra / "h20_v2_summary.json").exists()

    summary_obj = json.loads(out["summary_json"].read_text(encoding="utf-8"))
    prov = summary_obj["merged_shard_provenance"]
    assert Path(prov["H10A_Q_a"]).resolve() == (primary / "H10A_Q_a" / "result.json").resolve()
    assert Path(prov["H10A_F"]).resolve() == (extra / "H10A_F" / "result.json").resolve()

    # Legacy CLIP missing -> None in JSON and "—" in MD (never fabricated)
    t1_rows = summary_obj["main_matrix"]["tables"][0]["rows"]
    q_full = next(r for r in t1_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Online-PerRef-FullSystem")
    assert q_full["clip_t"] is None and q_full["clip_i"] is None and q_full["clip_sim"] is None
    q_ag = next(r for r in t1_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Online-PerRef-Aging")
    assert abs(float(q_ag["lpips"]) - 0.0285) < 1e-4  # primary won over extra's 0.999!

    # Table S2 mismatch detection + Table S10 Mean & Ratio-of-Sums E2E
    supp = json.loads(out["supplementary_json"].read_text(encoding="utf-8"))
    assert supp["s2_alignment_mismatch_count"] == 1
    assert supp["tables"]["S2_paired_significance"]["alignment_mismatch_count"] == 1
    assert "Refused to pair `1` misaligned row(s)" in out["supplementary_md"].read_text(encoding="utf-8")
    s10_headers = supp["tables"]["S10_aging_system_savings"]["headers"]
    assert "Mean E2E Spd" in s10_headers and "Ratio-of-Sums E2E Spd" in s10_headers

    # Expanded scan report + summary JSON
    exp_sum = json.loads(out["expanded_scan_summary_json"].read_text(encoding="utf-8"))
    exp_md = out["expanded_scan_report_md"].read_text(encoding="utf-8")
    assert len(exp_sum["cal12_all_arms"]) == 2
    ops = {r["arm"]: r for r in exp_sum["val12_operating_points"]}
    assert ops["Expanded-Safe-Downgraded"]["downgraded_label"] == "Fast"
    assert ops["Expanded-Safe-OverCap"]["downgraded_label"] == "Aggressive-OverCap"
    assert ops["Expanded-Fast-OverCap"]["downgraded_label"] == "Aggressive-OverCap"
    assert "100% retained across Blocks A–D" in exp_md


# ---------------------------------------------------------------------------
# 8. Cross-module signature check on h11_expanded_scan.py
# ---------------------------------------------------------------------------


def test_h11_expanded_scan_cross_module_signatures() -> None:
    src = (REPO_ROOT / "h20_suite" / "h11_expanded_scan.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)

    sigs = {
        "qwen_gen": set(inspect.signature(PerRefQwenSCARuntime.generate).parameters.keys()),
        "omni_gen": set(inspect.signature(PerRefOmniGen2SCARuntime.generate).parameters.keys()),
        "qwen_tc": set(inspect.signature(run_qwen_online_plus_teacache).parameters.keys()),
        "omni_tc": set(inspect.signature(run_omnigen2_online_plus_teacache).parameters.keys()),
        "qwen_cd": set(inspect.signature(run_qwen_online_plus_cachedit).parameters.keys()),
        "omni_cd": set(inspect.signature(run_omnigen2_online_plus_cachedit).parameters.keys()),
        "flux2": set(inspect.signature(run_flux2_request).parameters.keys()),
    }

    checked_calls = 0
    for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0)):
        if not isinstance(node, ast.Call):
            continue
        fn_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if fn_name not in (
            "generate",
            "run_qwen_online_plus_teacache",
            "run_omnigen2_online_plus_teacache",
            "run_qwen_online_plus_cachedit",
            "run_omnigen2_online_plus_cachedit",
            "run_flux2_request",
        ):
            continue
        checked_calls += 1
        kws = {kw.arg for kw in node.keywords if kw.arg is not None}
        if fn_name == "run_flux2_request":
            assert kws.issubset(sigs["flux2"]), f"L{node.lineno}: {kws - sigs['flux2']}"
        elif fn_name == "run_qwen_online_plus_teacache":
            assert kws.issubset(sigs["qwen_tc"]), f"L{node.lineno}: {kws - sigs['qwen_tc']}"
        elif fn_name == "run_omnigen2_online_plus_teacache":
            assert kws.issubset(sigs["omni_tc"]), f"L{node.lineno}: {kws - sigs['omni_tc']}"
        elif fn_name == "run_qwen_online_plus_cachedit":
            assert kws.issubset(sigs["qwen_cd"]), f"L{node.lineno}: {kws - sigs['qwen_cd']}"
        elif fn_name == "run_omnigen2_online_plus_cachedit":
            assert kws.issubset(sigs["omni_cd"]), f"L{node.lineno}: {kws - sigs['omni_cd']}"
        else:
            # Disambiguate .generate() calls by checking nearest model branch above node.lineno
            ctx_window = "\n".join(lines[max(0, node.lineno - 45) : min(len(lines), node.lineno + 3)])
            if "num_inference_steps" in kws:
                assert "omnigen2" in ctx_window.lower(), f"L{node.lineno}: num_inference_steps used outside omnigen2 branch"
                assert kws.issubset(sigs["omni_gen"]), f"L{node.lineno}: {kws - sigs['omni_gen']}"
            else:
                # Calls shared by both Qwen and OmniGen2 (e.g. D1 profiler) must be valid for BOTH
                short_ctx = "\n".join(lines[max(0, node.lineno - 8) : min(len(lines), node.lineno + 3)])
                if "omnigen2" in short_ctx.lower() and "else" in short_ctx.lower():
                    assert kws.issubset(sigs["qwen_gen"]) and kws.issubset(sigs["omni_gen"]), (
                        f"L{node.lineno}: shared generate mismatch qwen={kws - sigs['qwen_gen']} omni={kws - sigs['omni_gen']}"
                    )
                else:
                    assert kws.issubset(sigs["qwen_gen"]), f"L{node.lineno}: {kws - sigs['qwen_gen']}"

    assert checked_calls >= 30


# ---------------------------------------------------------------------------
# 9. Wave 4 Audit Regressions (SwiGLU MACs, FLUX.2 N1 obs_steps, N2 Exact MACs, Stride Union)
# ---------------------------------------------------------------------------


def test_flux2_estimate_macs_matches_swiglu_and_n1_obs_steps() -> None:
    from types import SimpleNamespace
    from h20_suite.flux2_runtime import estimate_flux2_macs

    inner = 24 * 128
    mlp_ratio = 3.0
    mlp_hidden = int(round(inner * mlp_ratio))
    fake_tr = SimpleNamespace(
        config=SimpleNamespace(
            joint_attention_dim=inner,
            num_attention_heads=24,
            attention_head_dim=128,
            mlp_ratio=mlp_ratio,
        ),
        transformer_blocks=[],
        single_transformer_blocks=[object()],
    )
    n_txt, n_out = 10, 20
    mac_nat, mac_meth = estimate_flux2_macs(
        fake_tr,
        n_txt=n_txt,
        n_out=n_out,
        ref_tokens=[],
        step_active_refs=[()],
        step_kv_refs=[()],
    )
    seq_q = n_txt + n_out
    expected_qkv = 4 * seq_q * inner * inner
    expected_ffn = seq_q * (inner * (2 * mlp_hidden) + mlp_hidden * inner)
    expected_attn = 2 * seq_q * seq_q * inner
    assert mac_nat == mac_meth == (expected_qkv + expected_ffn + expected_attn)

    # FLUX.2 4-step N1 obs_steps leaves step 3 skippable
    obs = build_obs_steps(4, start_step=2, interval=2)
    assert obs == (1, 2)
    plan = build_whole_site_skip_plan(
        {(3, 0, 0): 0.05, (3, 0, 1): 0.15},
        num_steps=4,
        branches=1,
        layer_groups=((0, 1), (2, 3)),
        obs_steps=obs,
        start_step=2,
        skip_fraction=0.5,
        alpha=0.5,
        mode="noisy_only",
    )
    assert (3, 0, 0) in plan.skip_sites


def test_h11_capture_r0_stride_parity_union_and_n2_exact_macs(tmp_path: Path, monkeypatch: Any) -> None:
    from types import SimpleNamespace
    import h20_suite.h11_expanded_scan as h11
    from h20_suite.naive_baselines import DBCacheConfig, run_qwen_online_plus_cachedit

    # Capture calls recorded by _capture_per_arm_r0_bank must cover opposite-parity tiered_start_steps + late25
    recorded_calls: dict[str, Any] = {}

    class _FakeQwenRT:
        n_layers = 2
        height = 512
        width = 512

        def generate(self, *args: Any, **kwargs: Any):
            recorded_calls["capture_cross_calls"] = kwargs.get("capture_cross_calls")
            return None, SimpleNamespace(nbytes=1024), {"sketch_bank": {"sk": True}}

    monkeypatch.setattr(h11, "resize_case_images", lambda case, resolution=512: ([], [], 512, 512))
    monkeypatch.setattr(h11, "build_qwen_schedule", lambda *a, **k: SimpleNamespace(name="Native"))
    sel_cfg = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        probe_layers=(0,),
        reuse_start_cross=8,
        within_anchor_step=7,
        tiered_start_steps=(8, 15),
        qwen_fallback_mode="late25",
        handoff_age=0,
        anchor_step_stride=2,
    )
    meta = h11._model_meta("qwen", 2)
    bundle = {"model": "qwen", "rt": _FakeQwenRT(), "meta": meta, "h_cal": 0}
    fake_case = {"id": "c0", "p1_prompt": "p0"}
    h11._capture_per_arm_r0_bank(
        bundle, fake_case, arm_spec={"kind": "online_cond", "selector_cfg": sel_cfg.to_dict()}, k_refs=2
    )
    cap_steps = sorted({c // 2 for c in recorded_calls["capture_cross_calls"]})
    # Start 8 (stride 2) produces even steps 8,10,12...; start 15 (stride 2) produces odd steps 15,17,19...; late25=22 even
    assert 8 in cap_steps and 10 in cap_steps and 15 in cap_steps and 17 in cap_steps and 22 in cap_steps

    # Verify Qwen N2 CacheDiT wrapper subtracts exact omitted_n2_macs (no multiplicative approximation)
    class _FakeBlock:
        pass

    class _FakeModel:
        transformer_blocks = [_FakeBlock() for _ in range(4)]

        def forward(self, *args: Any, **kwargs: Any):
            return None

    class _FakeCtx:
        call = 10
        group_sizes = [16, 8]
        n_text = 4
        ring_buf = None

        class schedule:
            @staticmethod
            def fresh_refs_for_call(c: int):
                return (0,)

            @staticmethod
            def retired_refs_for_call(c: int):
                return ()

            @staticmethod
            def cached_refs_for_call(c: int, l: int):
                return ()

    class _FakeRT:
        pipe = SimpleNamespace(_execution_device="cpu")
        cfg = 1.0
        model = _FakeModel()
        _active_ctx = _FakeCtx()

        def generate(self, *args: Any, **kwargs: Any):
            return None, None, {
                "theoretical_native_macs": 1000,
                "theoretical_method_macs": 800,
                "theoretical_macs_speedup": 1.25,
            }

    from contextlib import contextmanager
    import h20_suite.naive_baselines as nb
    import h20_suite.qwen_runtime as qr

    monkeypatch.setattr(
        qr,
        "per_ref_qwen_call_macs",
        lambda *a, **k: {"per_block_total": 50},
    )

    @contextmanager
    def _fake_install(*args: Any, on_skip_callback: Any = None, **kwargs: Any):
        class _DCStats:
            def summary(self):
                return {"skip_rate": 0.5, "effective_mac_speedup": 99.0}

        if on_skip_callback is not None:
            on_skip_callback()
        yield _DCStats()

    monkeypatch.setattr(nb, "install_qwen_cachedit", _fake_install)
    _, st_cd = run_qwen_online_plus_cachedit(
        _FakeRT(),
        images=[Image.new("RGB", (8, 8))],
        image_hashes=["h0"],
        prompt="p",
        seed=0,
        cross_bank=None,
        sketch_banks=[],
        cross_cfg=sel_cfg,
        dbcache_cfg=DBCacheConfig(fn_blocks=1, bn_blocks=1),
        num_steps=28,
        branches=1,
    )
    # mn_blocks = 4 - 1 - 1 = 2; per_block_total = 50 -> omitted = 100 -> eff_method = 700 -> speedup = 1000/700
    assert st_cd["omitted_n2_macs"] == 100
    assert st_cd["theoretical_method_macs"] == 700
    assert abs(st_cd["theoretical_macs_speedup"] - (1000.0 / 700.0)) < 1e-6
    assert st_cd["online_only_macs_speedup"] == 1.25


# ---------------------------------------------------------------------------
# 10. ff135802 Gap-Closure Regression Tests
# ---------------------------------------------------------------------------


def test_evaluate_mechanism_execution_validity_and_cal_selection_filter() -> None:
    from h20_suite.h11_expanded_scan import (
        _aggregate_cal_arm_summaries,
        evaluate_mechanism_execution_validity,
        select_val_candidates_from_cal_scan,
    )

    # N1 zero-skip vs valid
    n1_spec = {"kind": "online_cond", "noisy_ffn": {"enabled": True}}
    assert evaluate_mechanism_execution_validity(
        n1_spec, {"action_audit": {"n_noisy_skipped_sites": 0, "noisy_ffn_audit": {"executed_total_skips": 0}}}
    ) == (False, "n1_zero_skips")
    assert evaluate_mechanism_execution_validity(
        n1_spec, {"action_audit": {"n_noisy_skipped_sites": 4, "noisy_ffn_audit": {"executed_total_skips": 4}}}
    ) == (True, "ok")

    # N3 zero-skip vs valid
    n3_spec = {"kind": "online_cond", "late_cfg": {"enabled": True}}
    assert evaluate_mechanism_execution_validity(n3_spec, {"action_audit": {"n_late_cfg_skipped_steps": 0}}) == (
        False,
        "n3_zero_skips",
    )
    assert evaluate_mechanism_execution_validity(n3_spec, {"action_audit": {"n_late_cfg_skipped_steps": 2}}) == (
        True,
        "ok",
    )

    # N2 CacheDiT / TeaCache / FLUX.2 compute skip
    assert evaluate_mechanism_execution_validity(
        {"kind": "online_cond", "n2_kind": "cachedit"}, {"cachedit_stats": {"skipped_calls": 0}}
    ) == (False, "n2_cachedit_zero_skips")
    assert evaluate_mechanism_execution_validity(
        {"kind": "online_cond", "n2_kind": "cachedit"}, {"cachedit_stats": {"skipped_calls": 3}}
    ) == (True, "ok")
    assert evaluate_mechanism_execution_validity(
        {"kind": "online_cond", "n2_kind": "teacache"}, {"teacache_stats": {"skipped_calls": 0}}
    ) == (False, "n2_teacache_zero_skips")
    assert evaluate_mechanism_execution_validity(
        {"kind": "online_cond", "n2_kind": "teacache"}, {"teacache_stats": {"skipped_calls": 5}}
    ) == (True, "ok")
    flux_spec = {"kind": "online_cond", "flux2_noisy_skip_blocks": [0, 1]}
    assert evaluate_mechanism_execution_validity(flux_spec, {"noisy_skip_audit": {"compute_skip_executed": False}}) == (
        False,
        "n2_flux2_zero_compute_skips",
    )
    assert evaluate_mechanism_execution_validity(
        flux_spec, {"noisy_skip_audit": {"compute_skip_executed": False}}, is_quality_sim=True
    ) == (True, "ok")
    assert evaluate_mechanism_execution_validity(flux_spec, {"noisy_skip_audit": {"compute_skip_executed": True}}) == (
        True,
        "ok",
    )

    # Candidate selector filters mechanism_valid=False and is_quality_sim=True while summaries retain all rows
    cal_rows = [
        {
            "arm": "Invalid-ZeroSkip-Fast",
            "lpips": 0.020,
            "e2e_speedup": 2.50,
            "mac_speedup": 2.50,
            "mechanism_valid": False,
            "mechanism_invalid_reason": "n1_zero_skips",
            "arm_spec": n1_spec,
        },
        {
            "arm": "QualitySim-Only-Fast",
            "lpips": 0.022,
            "e2e_speedup": 2.10,
            "mac_speedup": 2.10,
            "mechanism_valid": True,
            "is_quality_sim": True,
            "arm_spec": flux_spec,
        },
        {
            "arm": "Valid-Real-Safe",
            "lpips": 0.032,
            "e2e_speedup": 1.40,
            "mac_speedup": 1.45,
            "mechanism_valid": True,
            "is_quality_sim": False,
            "arm_spec": {"kind": "static_cond", "s0": 8},
        },
    ]
    sums = {s["arm"]: s for s in _aggregate_cal_arm_summaries(cal_rows)}
    assert len(sums) == 3
    assert sums["Invalid-ZeroSkip-Fast"]["mechanism_valid"] is False
    assert sums["Invalid-ZeroSkip-Fast"]["mechanism_invalid_reasons"] == {"n1_zero_skips": 1}
    assert sums["QualitySim-Only-Fast"]["is_quality_sim"] is True

    picked = select_val_candidates_from_cal_scan(cal_rows, model="qwen")
    assert [c["source_arm"] for c in picked] == ["Valid-Real-Safe"]


def test_classify_val12_gate_status() -> None:
    from h20_suite.h11_expanded_scan import classify_val12_gate_status

    assert classify_val12_gate_status("Expanded-Safe", 0.025, 0.0) == (
        "failed_mechanism_invalid",
        "Invalid-ZeroSkip-Expanded-Safe",
        False,
    )
    assert classify_val12_gate_status("Expanded-Safe", 0.038, 1.0) == (
        "passed_safe",
        "Expanded-Safe",
        True,
    )
    # Safe > 0.040 and <= 0.050 downgrades honestly to Fast
    status, honest_lbl, passed = classify_val12_gate_status("Expanded-Safe", 0.045, 1.0)
    assert status == "passed_fast" and passed is True and "Fast" in honest_lbl
    assert classify_val12_gate_status("Expanded-Fast", 0.055, 1.0) == (
        "failed_overcap_diagnostic",
        "Diagnostic-OverCap-Expanded-Fast",
        False,
    )


def test_static_cond_refresh_steps_capture_contract(monkeypatch: Any) -> None:
    from types import SimpleNamespace
    import h20_suite.h11_expanded_scan as h11
    from h20_suite.qwen_runtime import build_aging_handoff_qwen_schedule

    captured_calls: dict[str, Any] = {}

    class _FakeRT:
        def generate(self, *args: Any, **kwargs: Any):
            captured_calls["capture_cross_calls"] = tuple(kwargs["capture_cross_calls"])
            return None, SimpleNamespace(nbytes=2048), {"sketch_bank": None}

    monkeypatch.setattr(h11, "resize_case_images", lambda case, resolution=512: ([Image.new("RGB", (8, 8))], ["h0"], 8, 8))
    meta = h11._ModelMeta(
        model="qwen",
        model_key="qwen-2509",
        n_steps=28,
        branches=2,
        base_s0=8,
        default_probe_step=4,
        probe_layers=(0,),
        early_s0s=(6, 8, 10, 12, 15),
        valid_probe_steps=(4,),
    )
    bundle = {"model": "qwen", "meta": meta, "rt": _FakeRT(), "h_cal": 6}
    static_spec = {"kind": "static_cond", "s0": 8, "handoff_age": 6, "refresh_steps": [16]}

    h11._capture_per_arm_r0_bank(bundle, {"id": "c0", "p1_prompt": "p"}, arm_spec=static_spec, k_refs=2)
    expected_sched = build_aging_handoff_qwen_schedule(
        "Ref-Check", 2, handoff_age_by_ref=[6, 6], start_step=8, within_anchor_step=7,
        refresh_steps=(16,), steps=28, branches=2,
    )
    expected_calls = tuple(expected_sched.cross_calls_needed())
    assert captured_calls["capture_cross_calls"] == expected_calls
    # Step 16 (calls 32, 33) is refreshed, and within-age 6 resets after step 16 (so 17..22 are within, 23..27 cross)
    assert 32 not in expected_calls and 33 not in expected_calls
    assert 28 in expected_calls and 46 in expected_calls

    # Dynamic swap guard: None in handoff_age_by_ref keeps ref 1 strictly "fresh" across all steps and branches
    swap_sched = build_aging_handoff_qwen_schedule(
        "Swap-Check", 2, handoff_age_by_ref=[6, None], start_step=8, within_anchor_step=7,
        refresh_steps=(16,), steps=28, branches=2,
    )
    assert all(swap_sched.actions[s][b][1] == "fresh" for s in range(28) for b in range(2))


def test_summarizer_h11_main_matrix_integration_and_extra_sections(tmp_path: Path) -> None:
    def _write_shard(root: Path, sid: str, obj: dict[str, Any]) -> None:
        sd = root / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", **obj}), encoding="utf-8")

    # Legacy-only dir: MAIN_TABLE_ARMS must stay strictly unchanged
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    _write_shard(
        legacy_dir,
        "H10A_Q_a",
        {
            "model": "qwen-2509",
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "total_request_s": 20.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Online-PerRef-Aging", "psnr": 30.0, "mse": 0.001, "lpips": 0.030, "total_request_s": 16.0, "native_total_request_s": 20.0, "e2e_speedup": 1.25, "mac_speedup": 1.25},
            ],
        },
    )
    leg_out = summarize_v2_run_directory(legacy_dir)
    leg_mat = json.loads(leg_out["main_matrix_json"].read_text(encoding="utf-8"))
    leg_q_t1_arms = [r["arm"] for r in leg_mat["tables"][0]["rows"] if r["model"] == "Qwen-Image-Edit-2509"]
    assert leg_q_t1_arms == leg_mat["arms"]

    # Combined H10A + H11 dir
    h11_dir = tmp_path / "h11"
    h11_dir.mkdir()
    _write_shard(
        h11_dir,
        "H10A_Q_a",
        {
            "model": "qwen-2509",
            "rows": [
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "total_request_s": 20.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Online-PerRef-Aging", "psnr": 30.0, "mse": 0.001, "lpips": 0.030, "total_request_s": 16.0, "native_total_request_s": 20.0, "e2e_speedup": 1.25, "mac_speedup": 1.25},
            ],
        },
    )
    _write_shard(
        h11_dir,
        "H11Q_val_gate",
        {
            "model": "qwen",
            "rows": [
                {"eval_id": "v0_r1", "case_id": "v0", "round_idx": 1, "seed": 1, "arm": "Expanded-Safe", "target_tier": "Safe", "gate_status": "passed_safe", "mechanism_valid": True, "lpips": 0.034, "psnr": 29.8, "mse": 0.001, "e2e_speedup": 1.38, "mac_speedup": 1.40, "resolution": 512},
                {"eval_id": "v0_r1", "case_id": "v0", "round_idx": 1, "seed": 1, "arm": "Diagnostic-OverCap-Expanded-Fast", "is_diagnostic_overcap": True, "lpips": 0.061, "e2e_speedup": 1.70, "resolution": 512},
            ],
        },
    )
    _write_shard(
        h11_dir,
        "H11Q_f36_a",
        {
            "model": "qwen",
            "rows": [
                # Must NOT overwrite legacy Native or include diagnostic/swap/1024/invalid
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Native", "lpips": 0.999, "e2e_speedup": 0.1, "resolution": 512},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Expanded-Safe", "target_tier": "Safe", "gate_status": "passed_safe", "mechanism_valid": True, "lpips": 0.032, "psnr": 29.9, "mse": 0.001, "total_request_s": 14.0, "native_total_request_s": 20.0, "e2e_speedup": 1.4286, "mac_speedup": 1.45, "resolution": 512},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Diagnostic-OverCap-Expanded-Fast", "is_diagnostic_overcap": True, "lpips": 0.062, "e2e_speedup": 1.80, "resolution": 512},
                {"eval_id": "sw0_r1", "case_id": "sw0", "round_idx": 1, "seed": 1, "arm": "Swap-Expanded-Safe", "is_swap_spot": True, "lpips": 0.041, "e2e_speedup": 1.20, "resolution": 512},
                {"eval_id": "sc_1024", "case_id": "sc", "round_idx": 1, "seed": 1, "arm": "Scale1024-Expanded-Safe", "lpips": 0.036, "e2e_speedup": 1.35, "resolution": 1024},
                {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "seed": 1, "arm": "Expanded-Fast-Bad", "mechanism_valid": False, "lpips": 0.010, "e2e_speedup": 2.00, "resolution": 512},
            ],
            "r5_sessions": [
                {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "R5-Expanded-Safe-0R", "r5_base_arm": "Expanded-Safe", "r5_variant": "0R", "r5_comparison_type": "0R_vs_1R", "mean_lpips": 0.035, "worst_lpips": 0.041, "amortized_speedup": 1.55, "mac_speedup": 1.60, "r0_capture_s": 18.0, "bank_int8_mib": 1200.0},
                {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "R5-Expanded-Safe-1R", "r5_base_arm": "Expanded-Safe", "r5_variant": "1R", "r5_comparison_type": "0R_vs_1R", "mean_lpips": 0.031, "worst_lpips": 0.037, "amortized_speedup": 1.48, "mac_speedup": 1.52, "r0_capture_s": 18.0, "bank_int8_mib": 1200.0},
            ],
            "scale_1024_records": [
                {"status": "ok", "case_id": "wf0", "k_refs": 3, "resolution": 1024, "arm": "Scale1024-Base50", "lpips": 0.030, "psnr": 30.2, "e2e_speedup": 1.25, "mac_speedup": 1.30, "bank_int8_mib": 4000.0},
                {"status": "ok", "case_id": "wf0", "k_refs": 3, "resolution": 1024, "arm": "Scale1024-Expanded-Safe", "lpips": 0.035, "psnr": 29.6, "e2e_speedup": 1.40, "mac_speedup": 1.44, "bank_int8_mib": 4200.0},
            ],
            "swap_spot_records": [
                {"swap_id": "swap0", "direction": "tail_swap", "arm": "Swap-Expanded-Safe", "lpips": 0.038, "psnr": 29.1, "ghost_dclip": -0.002, "new_ref_dclip": 0.001, "e2e_speedup": 1.22},
            ],
            "paired_timing_3x": [
                {"case_id": "c0", "repeat_idx": 0, "order_pos": 0, "arm": "Native", "total_request_s": 20.0, "denoise_s": 18.0, "nat_total_s": 20.0, "e2e_speedup": 1.0},
                {"case_id": "c0", "repeat_idx": 0, "order_pos": 1, "arm": "Expanded-Safe", "total_request_s": 14.0, "denoise_s": 12.0, "nat_total_s": 20.0, "e2e_speedup": 1.4286},
            ],
            "contact_sheets": {"wins": "/tmp/wins.png", "worst_lpips_failures": "/tmp/worst.png", "1024_and_swap": "/tmp/swap.png"},
        },
    )

    out = summarize_v2_run_directory(h11_dir)
    mat = json.loads(out["main_matrix_json"].read_text(encoding="utf-8"))
    t1_q = {r["arm"]: r for r in mat["tables"][0]["rows"] if r["model"] == "Qwen-Image-Edit-2509"}
    t2_q = {r["arm"]: r for r in mat["tables"][1]["rows"] if r["model"] == "Qwen-Image-Edit-2509"}
    t4_q = {r["arm"]: r for r in mat["tables"][3]["rows"] if r["model"] == "Qwen-Image-Edit-2509"}

    assert float(t1_q["Native"]["lpips"]) == 0.0  # legacy Native preserved
    assert "Expanded-Safe" in t1_q and t1_q["Expanded-Safe"]["type"] == "Online"
    assert "Diagnostic-OverCap-Expanded-Fast" not in t1_q
    assert "Swap-Expanded-Safe" not in t1_q
    assert "Scale1024-Expanded-Safe" not in t1_q
    assert "Expanded-Fast-Bad" not in t1_q
    assert "Expanded-Safe" in t2_q
    assert "Diagnostic-OverCap-Expanded-Fast" not in t2_q
    assert "R5-Expanded-Safe-0R" in t4_q and "R5-Expanded-Safe-1R" in t4_q

    supp = json.loads(out["supplementary_json"].read_text(encoding="utf-8"))
    s2_cmps = [row[1] for row in supp["tables"]["S2_paired_significance"]["rows"]]
    assert "Expanded-Safe vs Online-PerRef-Aging" in s2_cmps

    exp_md = out["expanded_scan_report_md"].read_text(encoding="utf-8")
    assert "## H11 R=5 Sessions (0R vs 1R / Handoff+1)" in exp_md
    assert "## H11 1024 K=3/4 Scaling (Base50 vs Expanded)" in exp_md
    assert "## H11 Dynamic Swap Spot Checks" in exp_md
    assert "## H11 3x Interleaved Paired Timing & Visual Contact Sheets" in exp_md
    assert "Mech Valid" in exp_md and "Gate Status" in exp_md


def test_qwen_lightning8_online_cachedit_and_teacache_few_step_skip_eligibility() -> None:
    from types import SimpleNamespace
    import torch.nn as nn
    from h20_suite.naive_baselines import (
        DBCacheConfig,
        _build_qwen_online_force_steps,
        install_qwen_cachedit,
    )
    from h20_suite.online_selector import OnlineSelectorConfig
    from h20_suite.qwen_runtime import build_aging_handoff_qwen_schedule

    cfg_ql = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=2,
        reuse_start_cross=4,
        within_anchor_step=3,
        handoff_age=2,
        qwen_fallback_mode="late25",
    )
    assert _build_qwen_online_force_steps(cfg_ql, 8, include_anchor_and_cross_start=False) == frozenset({2})
    assert _build_qwen_online_force_steps(cfg_ql, 8, include_anchor_and_cross_start=True) == frozenset({2})

    # Verify 28-step path keeps static expansion untouched
    cfg_q28 = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=4, reuse_start_cross=15, handoff_age=6)
    fs_28 = _build_qwen_online_force_steps(cfg_q28, 28, include_anchor_and_cross_start=False)
    assert {4, 14, 15, 21, 22}.issubset(fs_28)

    mid_computed: list[int] = []

    class _FakeBlock(nn.Module):
        def __init__(self, idx: int, cur_step_ref: dict[str, int]) -> None:
            super().__init__()
            self.idx = idx
            self.cur_step_ref = cur_step_ref

        def forward(self, hidden_states, encoder_hidden_states, **_kwargs):
            if self.idx == 1:
                mid_computed.append(self.cur_step_ref["step"])
            return encoder_hidden_states + 0.01, hidden_states + 0.1

    def _run_with_schedule(sched: Any, handoff_age: int) -> tuple[list[int], int]:
        mid_computed.clear()
        cur = {"step": 0}
        fake_tf = SimpleNamespace(
            zero_cond_t=False,
            img_in=lambda x: x,
            txt_norm=lambda x: x,
            txt_in=lambda x: x,
            time_text_embed=lambda ts, hs, _add: ts,
            pos_embed=lambda *_a, **_kw: None,
            transformer_blocks=[_FakeBlock(i, cur) for i in range(3)],
            norm_out=lambda hs, _t: hs,
            proj_out=lambda hs: hs,
        )
        dc_cfg = DBCacheConfig(fn_blocks=1, bn_blocks=1, max_warmup_steps=2, max_continuous_cached_steps=3, residual_diff_threshold=1.5)
        cfg_run = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=2, reuse_start_cross=4, handoff_age=handoff_age)
        force_steps = _build_qwen_online_force_steps(cfg_run, 8, include_anchor_and_cross_start=False)
        fake_tf.forward = lambda **_kw: None

        def _active_sig() -> Any:
            s = cur["step"]
            return (
                sched.fresh_refs_for_call(s),
                sched.retired_refs_for_call(s),
                tuple((rk, kind) for rk, kind, _ in sched.cached_refs_for_call(s, 0)),
            )

        with install_qwen_cachedit(
            fake_tf,
            cfg_spec=dc_cfg,
            num_steps=8,
            cfg=False,
            force_compute_steps=force_steps,
            force_compute_fn=lambda: bool(sched.within_capture_refs_for_call(cur["step"])),
            active_sig_fn=_active_sig,
        ) as dc_stats:
            hs = torch.ones((1, 8, 4))
            enc = torch.ones((1, 4, 4))
            enc_mask = torch.ones((1, 4), dtype=torch.bool)
            for s in range(8):
                cur["step"] = s
                fake_tf.forward(
                    hidden_states=hs,
                    encoder_hidden_states=enc,
                    encoder_hidden_states_mask=enc_mask,
                    timestep=torch.tensor([float(8 - s) / 8.0]),
                    img_shapes=[[(1, 2, 2), (1, 2, 2)]],
                )
        return list(mid_computed), int(dc_stats.skipped_calls)

    # Case 1: h=2 (steps 4,5 within; 6,7 cross) -> anchor step 3 forced; step 5 eligible and skipped
    sched_h2 = build_aging_handoff_qwen_schedule(
        "ql_h2", 2, start_step=4, within_anchor_step=3, handoff_age_by_ref=[2, 2], steps=8, branches=1
    )
    assert sched_h2.within_capture_refs_for_call(3) == (0, 1)
    comp_h2, skips_h2 = _run_with_schedule(sched_h2, handoff_age=2)
    assert 3 in comp_h2 and 4 in comp_h2 and 6 in comp_h2
    assert 5 not in comp_h2 and skips_h2 >= 1

    # Case 2: h=1 (step 4 within; 5,6,7 cross) -> step 6 eligible and skipped
    sched_h1 = build_aging_handoff_qwen_schedule(
        "ql_h1", 2, start_step=4, within_anchor_step=3, handoff_age_by_ref=[1, 1], steps=8, branches=1
    )
    comp_h1, skips_h1 = _run_with_schedule(sched_h1, handoff_age=1)
    assert 3 in comp_h1 and 5 in comp_h1
    assert 6 not in comp_h1 and skips_h1 >= 1

    # Case 3: late25 fallback capturing at step 5 -> step 5 MUST be forced compute
    sched_fb = build_aging_handoff_qwen_schedule(
        "ql_late25_fb", 2, start_step=6, within_anchor_step=5, handoff_age_by_ref=[2, 2], steps=8, branches=1
    )
    assert sched_fb.within_capture_refs_for_call(5) == (0, 1)
    comp_fb, _ = _run_with_schedule(sched_fb, handoff_age=2)
    assert 5 in comp_fb


def test_h11_flux2_execute_arm_defaults_non_crashing_on_active_refs_blocked(monkeypatch: Any) -> None:
    from types import SimpleNamespace
    import h20_suite.h11_expanded_scan as h11
    from h20_suite.metrics import OfflineClipImageMetric, OfflineLpipsMetric
    from h20_suite.online_selector import OnlineSelectorConfig

    seen_flags: list[bool] = []

    def _fake_flux2_request(
        _rt: Any,
        *,
        noisy_skip_mode: str = "sliced_noisy_delta",
        assert_noisy_skip_executed: bool = False,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        seen_flags.append(bool(assert_noisy_skip_executed))
        audit = {
            "noisy_skip_mode": noisy_skip_mode,
            "compute_skip_executed": False,
            "active_refs_blocked_skips": 8,
            "executed_block_skips": 0,
            "executed_ffn_skips": 0,
        }
        return {
            "image": Image.new("RGB", (8, 8)),
            "timings": {"total_request_s": 1.0, "denoise_s": 0.9},
            "theoretical_macs_speedup": 1.2,
            "noisy_skip_audit": audit,
            "action_audit": {"noisy_skip_audit": audit},
            "online_decision": {"fallback_mode": "none", "reuse_refs": [0], "fresh_refs": [1]},
        }

    monkeypatch.setattr(h11, "run_flux2_request", _fake_flux2_request)
    monkeypatch.setattr(h11, "make_gpu_observer", lambda *_a, **_kw: None)
    monkeypatch.setattr(h11, "clean_cuda", lambda *_a, **_kw: None)

    meta = h11._model_meta("flux2", 20)
    sel_cfg = OnlineSelectorConfig(
        model="flux2", mode="cross", probe_step=meta.default_probe_step, probe_layers=meta.probe_layers,
        reuse_start_cross=meta.base_s0, within_anchor_step=max(0, meta.base_s0 - 1), handoff_age=1,
    )
    bundle = {
        "model": "flux2",
        "meta": meta,
        "rt": SimpleNamespace(transformer=SimpleNamespace(single_transformer_blocks=[object()] * 20)),
        "dev": torch.device("cpu"),
        "h_cal": 1,
        "cross_cfg": sel_cfg,
    }
    asset = {
        "case": {"id": "c0", "category": "multi_object", "reference_count": 2},
        "imgs": [Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))],
        "hashes": ["h0", "h1"],
        "k_refs": 2,
        "fe": None,
        "bank": None,
        "sketches": {meta.default_probe_step: None},
        "prompt": "test prompt",
        "seed": 1,
        "ch": 8,
        "cw": 8,
        "nat_im": Image.new("RGB", (8, 8)),
        "nat_tot": 1.2,
        "nat_den": 1.1,
        "nat_ct": None,
        "nat_ci": None,
    }
    lpips_m = OfflineLpipsMetric(enabled=False)
    clip_m = OfflineClipImageMetric(None)

    base_spec = {
        "kind": "online_cond",
        "selector_cfg": sel_cfg.to_dict(),
        "flux2_noisy_skip_blocks": list(range(12, 20)),
        "flux2_noisy_reuse_steps": [3],
        "flux2_record_step": 2,
        "flux2_noisy_skip_mode": "whole_block_when_no_active_refs",
    }
    # 1. Default omitted -> False (no crash), row records mechanism_valid=False
    _, _, row = h11._execute_arm_on_shared_asset(
        bundle, asset, arm_name="D4-CondSafe+D2", arm_spec=base_spec,
        lpips_m=lpips_m, clip_m=clip_m, eval_id="c0_r1",
    )
    assert seen_flags[-1] is False
    assert row["mechanism_valid"] is False
    assert row["mechanism_invalid_reason"] == "n2_flux2_zero_compute_skips"

    # 2. Explicit True (Smoke 3) -> forwarded as True
    h11._execute_arm_on_shared_asset(
        bundle, asset, arm_name="Smoke3-N2-flux2",
        arm_spec={**base_spec, "assert_noisy_skip_executed": True},
        lpips_m=lpips_m, clip_m=clip_m, eval_id="smoke3_n2_flux2",
    )
    assert seen_flags[-1] is True

    # 3. _derive_minimal_ablations never propagates assert_noisy_skip_executed
    abls = h11._derive_minimal_ablations(
        bundle,
        [{"target_label": "Expanded-Fast", "arm_spec": {**base_spec, "assert_noisy_skip_executed": True}}],
    )
    noisy_abl = next(spec for name, spec in abls if "NoisyOnly" in name)
    assert "assert_noisy_skip_executed" not in noisy_abl


def test_pinned_alloc_oom_fallback_and_streaming_case_bank_lifecycle(monkeypatch: Any) -> None:
    import h20_suite.fused_int8_rope as fir
    import h20_suite.h11_expanded_scan as h11
    import h20_suite.qwen_runtime as qr

    # 1. _alloc_cpu_maybe_pinned falls back to unpinned CPU RAM on CUDA pinned-alloc OOM
    real_empty = torch.empty
    seen_pin_flags: list[bool] = []

    def _fail_pinned_empty(*args: Any, **kwargs: Any):
        pin = bool(kwargs.get("pin_memory", False))
        seen_pin_flags.append(pin)
        if pin:
            raise RuntimeError("CUDA error: out of memory (cudaHostAlloc)")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(fir.torch, "empty", _fail_pinned_empty)
    ten, actual_pin = fir._alloc_cpu_maybe_pinned(16, dtype=torch.uint8, pin_memory=True)
    assert actual_pin is False
    assert tuple(ten.shape) == (16,)
    assert seen_pin_flags == [True, False]

    # 2. PreRopeQwenKVBank.put_from_device disables pin_memory after unpinned fallback
    monkeypatch.setattr(qr.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        qr,
        "encode_pre_rope_grouped_int8",
        lambda *_a, **_kw: fir.PreRopeInt8KV(
            k_int8=torch.zeros((1, 4, 1, 8), dtype=torch.int8),
            k_scale=torch.ones((1, 4, 1, 1), dtype=torch.float16),
            v_int8=torch.zeros((1, 4, 1, 8), dtype=torch.int8),
            v_scale=torch.ones((1, 4, 1, 1), dtype=torch.float16),
            shape=(1, 4, 1, 8),
            layout="qwen",
            group_size=8,
            scale_dtype=torch.float16,
        ),
    )

    class _FakeUnpinnedKV:
        def __init__(self) -> None:
            self.packed_blob = torch.zeros(32, dtype=torch.uint8)
            self.k_int8 = torch.zeros(8, dtype=torch.int8)
            self.compressed_bytes = 32

    monkeypatch.setattr(qr, "copy_int8_kv_to_host_async", lambda *_a, **_kw: _FakeUnpinnedKV())
    bank_q = qr.PreRopeQwenKVBank(payload_dtype="int8", pin_memory=True, packed_int8=True)
    bank_q.put_from_device(0, 0, 0, torch.zeros((1, 4, 1, 8)), torch.zeros((1, 4, 1, 8)))
    assert bank_q.pin_memory is False

    # 3. _with_case_bank populates asset['bank'] on entry and clears it strictly even on exception
    class _FakeBank:
        def __init__(self) -> None:
            self.entries: dict[Any, Any] = {(0, 0, 0): "payload"}

        def clear(self) -> None:
            self.entries.clear()

    created_banks: list[_FakeBank] = []

    class _FakeRT:
        def generate(self, *_a: Any, **kwargs: Any):
            assert kwargs.get("populate_frontend_cache") is False
            bk = _FakeBank()
            created_banks.append(bk)
            return None, bk, {}

    meta = h11._model_meta("qwen", 60)
    bundle = {"model": "qwen", "meta": meta, "rt": _FakeRT(), "dev": torch.device("cpu")}
    asset: dict[str, Any] = {
        "case": {"id": "c0", "p1_prompt": "p1"},
        "imgs": [Image.new("RGB", (8, 8))],
        "hashes": ["h0"],
        "k_refs": 1,
        "fe": object(),
        "bank": None,
    }
    monkeypatch.setattr(h11, "clean_cuda", lambda *_a, **_kw: None)

    with h11._with_case_bank(bundle, asset, min_s0=15) as ast_in:
        assert ast_in["bank"] is created_banks[0]
        assert len(created_banks[0].entries) == 1
    assert asset["bank"] is None
    assert created_banks[0].entries == {}

    with pytest.raises(ValueError, match="boom"):
        with h11._with_case_bank(bundle, asset, min_s0=15):
            assert asset["bank"] is created_banks[1]
            raise ValueError("boom")
    assert asset["bank"] is None
    assert created_banks[1].entries == {}


def test_val12_bundle_name_and_holdout12_alias() -> None:
    from h20_suite.common import load_multiref_bundle

    h12 = load_multiref_bundle("multiref_holdout12")["cases"]
    v12_alias = load_multiref_bundle("multiref_val12")["cases"]
    assert len(h12) == 12 and len(v12_alias) == 12
    assert [c["id"] for c in h12] == [c["id"] for c in v12_alias]
    for c in h12:
        assert c.get("p1_prompt") and c.get("s1_prompt") and c.get("s2_prompt")

    for rel in ("h20_suite/h11_expanded_scan.py", "h20_suite/h10_aging_main.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"multiref_val12"' not in src, f"Unexpected stale multiref_val12 reference in {rel}"
