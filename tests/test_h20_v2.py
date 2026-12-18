# SPDX-License-Identifier: Apache-2.0
"""CPU/GPU unit tests for Phase-2 (v2) H0-H3 multi-ref multi-round components."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.contract import SCARefPlan
from h20_suite.env_paths import ASSETS_ROOT, verify_v2_assets
from h20_suite.flux2_runtime import mutate_flux2_plans_from_decision
from h20_suite.fused_int8_rope import (
    BoundedPinnedRingBuffer,
    dequantize_grouped_int8,
    encode_pre_rope_grouped_int8,
    triton_available,
    triton_int8_dequant_rope_k_and_v_scatter,
    unpack_packed_int8_blob,
)
from h20_suite.h3_system_ortho_finaltest import run_real_host_ram_eviction_benchmark
from h20_suite.metrics import compute_full_quality_metrics, paired_bootstrap_ci
from h20_suite.online_selector import (
    CleanAnchorPool,
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineSelectorConfig,
    decide_per_ref_action,
)
from h20_suite.qwen_runtime import build_qwen_schedule, mutate_qwen_schedule_from_decision
from h20_suite.teacache_baseline import LINEAR_TEACACHE_COEFFS, install_flux2_teacache, install_qwen_teacache
from scripts.summarize_h20_v2 import summarize_v2_run_directory


def test_v2_assets_disjoint_and_categories() -> None:
    info = verify_v2_assets(ASSETS_ROOT)
    assert info["verified_files"] == 188
    assert info["bundles"]["multiref_cal12"]["cases"] == 12
    assert info["bundles"]["multiref_final36"]["cases"] == 36
    assert info["disjoint_keys"] == 66
    assert info["disjoint_hashes"] == 150

    cal_reg = json.loads((ASSETS_ROOT / "multiref_cal12" / "REGISTRATION.json").read_text(encoding="utf-8"))
    fin_reg = json.loads((ASSETS_ROOT / "multiref_final36" / "REGISTRATION.json").read_text(encoding="utf-8"))
    assert len({c["task_type"] for c in cal_reg["cases"]}) == 6
    assert len({c["task_type"] for c in fin_reg["cases"]}) == 6


def test_packed_int8_single_dma_and_ring_profile() -> None:
    torch.manual_seed(0)
    k = torch.randn((1, 48, 4, 128), dtype=torch.bfloat16)
    v = torch.randn((1, 48, 4, 128), dtype=torch.bfloat16)
    pkt = encode_pre_rope_grouped_int8(k, v, layout="qwen", group_size=32)
    packed = pkt.pack_contiguous(pin_memory=False)
    assert packed.is_packed
    assert packed.packed_blob is not None
    unpacked = unpack_packed_int8_blob(
        packed.packed_blob, shape=packed.shape, layout=packed.layout, group_size=32, scale_dtype=packed.scale_dtype
    )
    assert torch.equal(unpacked.k_int8, pkt.k_int8)
    assert torch.equal(unpacked.v_int8, pkt.v_int8)
    assert torch.equal(unpacked.k_scale, pkt.k_scale)
    assert torch.equal(unpacked.v_scale, pkt.v_scale)

    ring = BoundedPinnedRingBuffer(
        max_tokens=64, heads=4, head_dim=128, mode="int8", group_size=32, n_slots=3, device="cpu", packed_int8=True
    )
    ring.prefetch(("p0", 0, 0), packed)
    ring.prefetch(("p1", 0, 1), packed)
    _, dev_pkt = ring.wait_ready(("p0", 0, 0))
    assert torch.equal(dev_pkt.k_int8, pkt.k_int8)
    ring.release(("p0", 0, 0))
    ring.release(("p1", 0, 1))
    prof = ring.profile_stats()
    assert prof["packed_int8"] is True
    assert prof["prefetch_count"] == 2
    assert prof["n_dma_calls"] == 2  # single-DMA per item vs 4 unpacked

    if torch.cuda.is_available() and triton_available():
        dev = torch.device("cuda:0")
        ring_g = BoundedPinnedRingBuffer(
            max_tokens=64, heads=4, head_dim=128, mode="int8", group_size=32, n_slots=3, device=dev, packed_int8=True
        )
        pin_pkt = packed.pack_contiguous(pin_memory=True)
        ring_g.prefetch(("g", 0, 0), pin_pkt)
        _, g_dev = ring_g.wait_ready(("g", 0, 0))
        cos = torch.ones((48, 128), dtype=torch.float32, device=dev)
        sin = torch.zeros((48, 128), dtype=torch.float32, device=dev)
        k_out = torch.empty((1, 48, 4, 128), dtype=torch.bfloat16, device=dev)
        v_out = torch.empty((1, 48, 4, 128), dtype=torch.bfloat16, device=dev)
        triton_int8_dequant_rope_k_and_v_scatter(
            g_dev.k_int8, g_dev.k_scale, g_dev.v_int8, g_dev.v_scale, cos, sin, k_out, v_out, layout="qwen"
        )
        ref_k = dequantize_grouped_int8(g_dev.k_int8, g_dev.k_scale, out_dtype=torch.bfloat16)
        assert torch.allclose(k_out, ref_k, atol=1e-2, rtol=1e-2)
        ring_g.release(("g", 0, 0))
        assert ring_g.profile_stats()["n_dma_calls"] == 1
        assert ring_g.profile_stats()["n_cpu_stage_fallbacks"] == 0


def test_online_observer_addref_pool_and_mutations() -> None:
    torch.manual_seed(1)
    sk0 = GpuSketchBank(probe_step=1, probe_layers=(0, 4), pool_stride=4, n_refs=2)
    k_ref0 = torch.randn((1, 32, 4, 64), dtype=torch.bfloat16)
    k_ref1 = torch.randn((1, 32, 4, 64), dtype=torch.bfloat16)
    for lay in (0, 4):
        sk0.put_from_device(lay, 0, k_ref0)
        sk0.put_from_device(lay, 1, k_ref1)

    cfg = OnlineSelectorConfig(
        model="flux2", mode="cross", probe_step=1, probe_layers=(0, 4),
        tau_reuse=0.30, tau_fallback=0.60, always_keep_top1_fresh_if_hetero=1.20, reuse_start_cross=2,
    )
    # K=3 tests Add-Ref guard (ref 2 absent from sk0 -> forced score=999.0 -> kept fresh)
    obs = GpuOnlineDriftObserver(cfg, n_refs=3, sketch_banks=[sk0], device="cpu")
    for lay in (0, 4):
        obs.observe_layer(lay, 0, k_ref0 + 0.02 * torch.randn_like(k_ref0))  # low drift
        obs.observe_layer(lay, 1, torch.randn_like(k_ref1) * 3.0)            # high drift
        obs.observe_layer(lay, 2, torch.randn_like(k_ref0))                  # newly added ref
    dec = obs.finalize_and_decide()
    assert dec.per_ref_scores[2] == 999.0
    assert dec.reuse_refs == (0,)
    assert dec.fresh_refs == (1, 2)
    assert dec.fallback_mode == "none"

    # FLUX.2 plan mutation preserves token_mask & retire_step
    tok_mask = torch.ones(32, dtype=torch.bool)
    plans = {
        0: SCARefPlan(ref_idx=0, ref_sha256="a", reuse_steps=(), retire_step=3),
        1: SCARefPlan(ref_idx=1, ref_sha256="b", reuse_steps=(), token_mask=tok_mask),
        2: SCARefPlan(ref_idx=2, ref_sha256="c", reuse_steps=()),
    }
    mutate_flux2_plans_from_decision(plans, ["a", "b", "c"], dec, cfg, num_inference_steps=4)
    assert plans[0].reuse_steps == [2] and plans[0].retire_step == 3
    assert plans[1].reuse_steps == [] and plans[1].token_mask is tok_mask
    assert plans[2].reuse_steps == []

    # Qwen schedule mutation: cross, late25 fallback, and within
    base_q = build_qwen_schedule("Native", 3, retire_steps_by_ref={0: 21})
    cfg_q = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=4, probe_layers=(0, 15), qwen_fallback_mode="late25")
    dec_l25 = decide_per_ref_action({0: 0.9, 1: 0.9, 2: 0.9}, cfg_q)
    assert dec_l25.fallback_mode == "late25"
    sch_l25 = mutate_qwen_schedule_from_decision(base_q, dec_l25, cfg_q)
    assert sch_l25.retire_steps_by_ref == ((0, 21),)
    assert sch_l25.actions[22][0][1] == "cross"
    assert sch_l25.actions[18][0][1] == "fresh"

    cfg_w = OnlineSelectorConfig(model="qwen", mode="within", probe_step=4, probe_layers=(0, 15), within_anchor_step=14)
    dec_w = decide_per_ref_action({0: 0.05, 1: 0.8}, cfg_w)
    sch_w = mutate_qwen_schedule_from_decision(build_qwen_schedule("Native", 2), dec_w, cfg_w)
    assert sch_w.actions[15][0][0] == "within"
    assert sch_w.origins[15][0][0] == 14
    assert sch_w.within_capture_refs_for_call(14 * 2) == (0,)

    # CleanAnchorPool always preserves entry 0 and evicts LRU among promoted anchors
    pool = CleanAnchorPool(max_anchors=2)
    b0, b1, b2 = SimpleNamespace(clear=lambda: None), SimpleNamespace(clear=lambda: None), SimpleNamespace(clear=lambda: None)
    pool.add_clean_anchor(b0, GpuSketchBank(0, (0,)), round_idx=0)
    pool.add_clean_anchor(b1, GpuSketchBank(0, (0,)), round_idx=3)
    pool.mark_hit(0, round_idx=4)
    pool.add_clean_anchor(b2, GpuSketchBank(0, (0,)), round_idx=6)
    assert [e.round_idx for e in pool.entries] == [0, 6]


def test_teacache_synthetic_qwen_and_flux2() -> None:
    class MockQwenBlock(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.img_norm1 = nn.LayerNorm(dim)
            self.img_mod = nn.Linear(dim, dim * 4)

        def _modulate(self, x: torch.Tensor, mod: torch.Tensor, _idx: Any = None):
            shift, scale = mod.chunk(2, dim=-1)
            return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), scale.unsqueeze(1)

        def forward(self, hidden_states, encoder_hidden_states, **_kwargs):
            return encoder_hidden_states, hidden_states + 0.05

    class MockQwenTransformer(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.zero_cond_t = False
            self.img_in = nn.Linear(dim, dim)
            self.txt_norm = nn.LayerNorm(dim)
            self.txt_in = nn.Linear(dim, dim)
            self.time_text_embed = lambda ts, hs, _a=None: ts.unsqueeze(-1).expand(hs.shape[0], dim)
            self.pos_embed = lambda *_a, **_kw: None
            self.transformer_blocks = nn.ModuleList([MockQwenBlock(dim)])
            self.norm_out = lambda x, _t: x
            self.proj_out = nn.Linear(dim, dim)

    mq = MockQwenTransformer()
    hs = torch.randn((1, 8, 16))
    enc = torch.randn((1, 4, 16))
    with install_qwen_teacache(mq, rel_l1_thresh=0.5, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=4, cfg=True) as st_q:
        for s in range(4):
            t_in = torch.tensor([1.0 - s * 0.01])
            for _branch in range(2):
                out = mq(hs, enc, timestep=t_in, return_dict=False)[0]
                assert out.shape == hs.shape
    assert st_q.total_calls == 8
    assert st_q.skipped_calls > 0
    assert len(st_q.summary()["rel_l1_traces"]["b0"]) > 0

    class MockFlux2Block(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)

        def forward(self, hidden_states, encoder_hidden_states, **_kwargs):
            return encoder_hidden_states, hidden_states + 0.03

    class MockFlux2Single(nn.Module):
        def forward(self, hidden_states, **_kwargs):
            return hidden_states + 0.01

    class MockFlux2Transformer(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.x_embedder = nn.Linear(dim, dim)
            self.context_embedder = nn.Linear(dim, dim)
            self.time_guidance_embed = lambda ts, _g=None: ts.unsqueeze(-1).expand(ts.shape[0], dim)
            self.double_stream_modulation_img = lambda te: torch.zeros((te.shape[0], dim * 6))
            self.double_stream_modulation_txt = lambda te: torch.zeros((te.shape[0], dim * 6))
            self.single_stream_modulation = lambda te: torch.zeros((te.shape[0], dim * 3))
            self.pos_embed = lambda ids: (torch.zeros((ids.shape[0], dim)), torch.zeros((ids.shape[0], dim)))
            self.transformer_blocks = nn.ModuleList([MockFlux2Block(dim)])
            self.single_transformer_blocks = nn.ModuleList([MockFlux2Single()])
            self.norm_out = lambda x, _t: x
            self.proj_out = nn.Linear(dim, dim)

    mf = MockFlux2Transformer()
    img_ids = torch.zeros((1, 8, 4), dtype=torch.long)
    txt_ids = torch.zeros((1, 4, 4), dtype=torch.long)
    with install_flux2_teacache(mf, rel_l1_thresh=0.5, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=4) as st_f:
        for s in range(4):
            t_in = torch.tensor([1.0 - s * 0.01])
            out_f = mf(hs, enc, timestep=t_in, img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]
            assert out_f.shape == hs.shape
    assert st_f.total_calls == 4
    assert st_f.skipped_calls > 0


def test_metrics_and_bootstrap_ci() -> None:
    arr1 = np.full((32, 32, 3), 120, dtype=np.uint8)
    arr2 = np.full((32, 32, 3), 130, dtype=np.uint8)
    im1, im2 = Image.fromarray(arr1), Image.fromarray(arr2)
    m_same = compute_full_quality_metrics(im1, im1, prompt="hello")
    assert m_same["exact_rgb_match"] is True
    assert m_same["rgb_mean_shift"] == 0.0
    m_diff = compute_full_quality_metrics(im1, im2, prompt="hello")
    assert m_diff["exact_rgb_match"] is False
    assert abs(m_diff["rgb_mean_shift"] - 10.0) < 1e-4

    ci = paired_bootstrap_ci([0.02, 0.03, 0.025, 0.035], n_boot=500, seed=0)
    assert ci["n"] == 4
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]


def test_real_host_ram_eviction_and_summarizer_merge(tmp_path: Path) -> None:
    ev_rows = run_real_host_ram_eviction_benchmark(budgets_mib=[64, 128], n_sessions=6, n_rounds=4, seed=7)
    by_pair = {(r["ram_budget_mib"], r["policy"]): r for r in ev_rows}
    for cap in (64, 128):
        assert by_pair[(cap, "ValueDensity")]["hit_rate"] >= by_pair[(cap, "LRU")]["hit_rate"]
        assert by_pair[(cap, "ValueDensity")]["recompute_cost_s"] <= by_pair[(cap, "LRU")]["recompute_cost_s"]

    # Mock H3FQ_a and H3FQ_b merge
    run_dir = tmp_path / "run_v2"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "RUN_PLAN_V2.json").write_text(json.dumps({"host": "test", "mode": "smoke"}), encoding="utf-8")
    for sid, rows in (
        ("H3FQ_a", [{"eval_id": "c1_r1", "case_id": "c1", "category": "multi_object", "arm": "Online-PerRef-AsyncPackedINT8", "psnr": 30.0, "lpips": 0.02, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.3, "e2e_speedup": 1.25, "fallback_mode": "none"}]),
        ("H3FQ_b", [{"eval_id": "c2_r1", "case_id": "c2", "category": "scene_object", "arm": "Online-PerRef-AsyncPackedINT8", "psnr": 28.0, "lpips": 0.03, "delta_clip_t": -0.01, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.3, "e2e_speedup": 1.20, "fallback_mode": "none"}]),
    ):
        sdir = run_dir / sid
        sdir.mkdir(parents=True)
        (sdir / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", "gpu_idx": 0, "wall_seconds": 1.0, "rows": rows}), encoding="utf-8")
    out = summarize_v2_run_directory(run_dir)
    merged = json.loads(out["summary_json"].read_text(encoding="utf-8"))["final36_qwen_merged"]
    assert merged["n_cases"] == 2
    assert merged["n_eval_points"] == 2
    assert len(merged["category_breakdown"]) == 2
