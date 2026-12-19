# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase-2.1 (v2.1) naive baselines (Cache-DiT, ToCa, RegionE), public datasets, and summarizer."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.env_paths import find_imgedit_dataset, find_magicbrush_dataset
from h20_suite.fused_int8_rope import BoundedPinnedRingBuffer
from h20_suite.h1_cal_val_selector import run_shard as run_h1_shard
from h20_suite.h4_naive_baselines import _pick_safe_and_fast
from h20_suite.h5_ortho_scaling_probe import _aggregate_ortho_rows
from h20_suite.metrics import cluster_bootstrap_ci, summarize_psnr_mse
from h20_suite.naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    _NaiveRegionEFlux2DualProcessor,
    _NaiveRegionEFlux2SingleProcessor,
    _NaiveRegionEQwenAttnProcessor,
    install_flux2_cachedit,
    install_flux2_toca,
    install_qwen_cachedit,
    install_qwen_toca,
    multiref_region_partition,
    suggest_cachedit_candidates,
)
from h20_suite.online_selector import OnlineSelectorConfig, decide_per_ref_action
from h20_suite.public_datasets import load_imgedit_sessions, load_magicbrush_sessions
from h20_suite.qwen_runtime import build_qwen_schedule, mutate_qwen_schedule_from_decision
from scripts.summarize_h20_v2 import summarize_v2_run_directory


def _make_tiny_qwen() -> QwenImageTransformer2DModel:
    torch.manual_seed(0)
    m = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=3,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        guidance_embeds=False,
        axes_dims_rope=(4, 6, 6),
        zero_cond_t=True,
    )
    m.eval()
    return m


def _make_tiny_flux2() -> Flux2Transformer2DModel:
    torch.manual_seed(0)
    m = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        timestep_guidance_channels=16,
        mlp_ratio=2.0,
        axes_dims_rope=(4, 4, 4, 4),
        guidance_embeds=False,
    )
    m.eval()
    return m


def test_cachedit_parity_skip_and_restore_on_real_tiny_transformers() -> None:
    mq = _make_tiny_qwen()
    hs_q = torch.randn((1, 8 + 8, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 4), (1, 2, 4)]]
    t_steps = [1.0, 0.99, 0.98, 0.50]

    with torch.no_grad():
        ref_q = mq(
            hidden_states=hs_q,
            encoder_hidden_states=enc_q,
            encoder_hidden_states_mask=enc_mask_q,
            timestep=torch.tensor([t_steps[0]]),
            img_shapes=img_shapes_q,
            return_dict=False,
        )[0]

        cfg0 = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=3, residual_diff_threshold=0.0)
        with install_qwen_cachedit(mq, cfg_spec=cfg0, num_steps=4, cfg=True) as st0:
            for i, tv in enumerate(t_steps):
                for br in range(2):
                    out = mq(
                        hidden_states=hs_q,
                        encoder_hidden_states=enc_q,
                        encoder_hidden_states_mask=enc_mask_q,
                        timestep=torch.tensor([tv]),
                        img_shapes=img_shapes_q,
                        return_dict=False,
                    )[0]
                    if i == 0 and br == 0:
                        assert torch.allclose(out, ref_q, atol=1e-5, rtol=1e-5)
        assert st0.skipped_calls == 0

        # Large threshold triggers caching on intermediate calls with CFG branch isolation
        cfg_skip = DBCacheConfig(fn_blocks=1, bn_blocks=1, max_warmup_steps=1, max_continuous_cached_steps=2, residual_diff_threshold=5.0)
        with install_qwen_cachedit(mq, cfg_spec=cfg_skip, num_steps=4, cfg=True) as st_s:
            for tv in t_steps:
                for _br in range(2):
                    _ = mq(
                        hidden_states=hs_q,
                        encoder_hidden_states=enc_q,
                        encoder_hidden_states_mask=enc_mask_q,
                        timestep=torch.tensor([tv]),
                        img_shapes=img_shapes_q,
                        return_dict=False,
                    )[0]
        assert st_s.skipped_calls >= 2
        assert "b0" in st_s.branches and "b1" in st_s.branches
        assert st_s.effective_mac_speedup > 1.0
        # Verify forward cleanly restored
        restored_q = mq(
            hidden_states=hs_q,
            encoder_hidden_states=enc_q,
            encoder_hidden_states_mask=enc_mask_q,
            timestep=torch.tensor([t_steps[0]]),
            img_shapes=img_shapes_q,
            return_dict=False,
        )[0]
        assert torch.allclose(restored_q, ref_q, atol=1e-5, rtol=1e-5)

    # Tiny FLUX.2
    mf = _make_tiny_flux2()
    hs_f = torch.randn((1, 8, 16))
    enc_f = torch.randn((1, 5, 32))
    img_ids_f = torch.zeros((1, 8, 4), dtype=torch.long)
    img_ids_f[0, :4, 1] = torch.tensor([0, 0, 1, 1])
    img_ids_f[0, :4, 2] = torch.tensor([0, 1, 0, 1])
    img_ids_f[0, 4:, 0] = 10
    img_ids_f[0, 4:, 1] = torch.tensor([0, 0, 1, 1])
    img_ids_f[0, 4:, 2] = torch.tensor([0, 1, 0, 1])
    txt_ids_f = torch.zeros((1, 5, 4), dtype=torch.long)

    with torch.no_grad():
        ref_f = mf(hs_f, enc_f, timestep=torch.tensor([1.0]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
        cands = suggest_cachedit_candidates([[0.05, 0.12]], is_flux2=True)
        assert len(cands) == 4 and cands == sorted(cands)

        cfg_f = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=2, residual_diff_threshold=5.0)
        with install_flux2_cachedit(mf, cfg_spec=cfg_f, num_steps=4) as st_f:
            for s, tv in enumerate(t_steps):
                out_f = mf(hs_f, enc_f, timestep=torch.tensor([tv]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
                if s == 0:
                    assert torch.allclose(out_f, ref_f, atol=1e-5, rtol=1e-5)
        assert st_f.skipped_calls >= 1
        restored_f = mf(hs_f, enc_f, timestep=torch.tensor([1.0]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
        assert torch.allclose(restored_f, ref_f, atol=1e-5, rtol=1e-5)


def test_toca_full_step_parity_partial_scatter_and_restore() -> None:
    mq = _make_tiny_qwen()
    hs_q = torch.randn((1, 8, 16))
    enc_q = torch.randn((1, 4, 32))
    enc_mask_q = torch.ones((1, 4), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2)]]

    with torch.no_grad():
        ref0 = mq(hs_q, enc_q, enc_mask_q, timestep=torch.tensor([1.0]), img_shapes=img_shapes_q, return_dict=False)[0]
        tcfg_q = ToCaConfig(num_steps=4, num_layers=3, fresh_ratio=0.25, fresh_threshold=4)
        with install_qwen_toca(mq, cfg_spec=tcfg_q, cfg=True) as st_q:
            for s, tv in enumerate([1.0, 0.75, 0.5, 0.25]):
                for br in range(2):
                    out = mq(hs_q, enc_q, enc_mask_q, timestep=torch.tensor([tv]), img_shapes=img_shapes_q, return_dict=False)[0]
                    if s == 0 and br == 0:
                        assert torch.allclose(out, ref0, atol=1e-5, rtol=1e-5)
        assert st_q.full_steps == 2 and st_q.toca_steps == 2
        assert st_q.effective_mac_speedup > 1.0
        restored_q = mq(hs_q, enc_q, enc_mask_q, timestep=torch.tensor([1.0]), img_shapes=img_shapes_q, return_dict=False)[0]
        assert torch.allclose(restored_q, ref0, atol=1e-5, rtol=1e-5)

    mf = _make_tiny_flux2()
    hs_f = torch.randn((1, 8, 16))
    enc_f = torch.randn((1, 4, 32))
    img_ids_f = torch.zeros((1, 8, 4), dtype=torch.long)
    img_ids_f[0, :4, 1] = torch.tensor([0, 0, 1, 1])
    img_ids_f[0, :4, 2] = torch.tensor([0, 1, 0, 1])
    img_ids_f[0, 4:, 0] = 10
    img_ids_f[0, 4:, 1] = torch.tensor([0, 0, 1, 1])
    img_ids_f[0, 4:, 2] = torch.tensor([0, 1, 0, 1])
    txt_ids_f = torch.zeros((1, 4, 4), dtype=torch.long)

    with torch.no_grad():
        ref_f = mf(hs_f, enc_f, timestep=torch.tensor([1.0]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
        tcfg_f = ToCaConfig(num_steps=4, num_layers=4, fresh_ratio=0.25, fresh_threshold=4)
        with install_flux2_toca(mf, cfg_spec=tcfg_f) as st_f:
            for s, tv in enumerate([1.0, 0.75, 0.5, 0.25]):
                out_f = mf(hs_f, enc_f, timestep=torch.tensor([tv]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
                if s == 0:
                    assert torch.allclose(out_f, ref_f, atol=1e-5, rtol=1e-5)
        assert st_f.full_steps == 2 and st_f.toca_steps == 2
        assert st_f.effective_mac_speedup > 1.0
        restored_f = mf(hs_f, enc_f, timestep=torch.tensor([1.0]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
        assert torch.allclose(restored_f, ref_f, atol=1e-5, rtol=1e-5)


def test_regione_multiref_partition_and_naive_processors() -> None:
    torch.manual_seed(2)
    ref0 = torch.randn((1, 16, 16))  # 4x4
    ref1 = torch.randn((1, 24, 16))  # mismatched 4x6 grid
    est = ref0.clone()
    est[:, :6, :] += 5.0  # first 6 tokens heavily edited
    ed, uned = multiref_region_partition(
        est, [ref0, ref1], grid_h=4, grid_w=4, ref_grids=[(4, 4), (4, 6)], threshold=0.80, erosion_dilation=False
    )
    assert ed.shape[1] >= 1
    assert ed.shape[1] + uned.shape[1] == 16

    # Empty-edited guard
    ed_guard, uned_guard = multiref_region_partition(
        ref0, [ref0], grid_h=4, grid_w=4, ref_grids=[(4, 4)], threshold=0.80, erosion_dilation=True
    )
    assert ed_guard.shape[1] >= 1
    assert ed_guard.shape[1] + uned_guard.shape[1] == 16

    # Verify _NaiveRegionEQwenAttnProcessor clone+overwrite parity on unchanged inputs
    mq = _make_tiny_qwen()
    blk_q = mq.transformer_blocks[0]
    img_in = torch.randn((1, 8, 32))
    txt_in = torch.randn((1, 3, 32))
    freqs = (torch.randn((8, 8)), torch.randn((3, 8)))
    # Convert cos/sin real freqs properly with model pos_embed
    freqs = mq.pos_embed([[(1, 2, 2), (1, 2, 2)]], max_txt_seq_len=3, device=img_in.device)
    edited_ids = torch.tensor([0, 2], dtype=torch.long)
    state_q = {
        "kv_action": "store_full",
        "branch": "cond",
        "edited_ids_1d": edited_ids,
        "query_freqs": freqs[0][edited_ids],
    }
    proc_q = _NaiveRegionEQwenAttnProcessor(0, blk_q.attn.processor, state_q)
    with torch.no_grad():
        full_img_out, full_txt_out = proc_q(blk_q.attn, img_in, txt_in, image_rotary_emb=freqs)
        state_q["kv_action"] = "update_local"
        loc_img_out, loc_txt_out = proc_q(blk_q.attn, img_in[:, edited_ids, :], txt_in, image_rotary_emb=freqs)
        assert torch.allclose(loc_img_out, full_img_out[:, edited_ids, :], atol=1e-5, rtol=1e-5)
        assert torch.allclose(loc_txt_out, full_txt_out, atol=1e-5, rtol=1e-5)

    # Verify FLUX.2 dual & single naive RegionE processors
    mf = _make_tiny_flux2()
    d_blk = mf.transformer_blocks[0]
    s_blk = mf.single_transformer_blocks[0]
    img_ids_f = torch.zeros((8, 4), dtype=torch.long)
    txt_ids_f = torch.zeros((3, 4), dtype=torch.long)
    full_rot = mf.pos_embed(torch.cat([txt_ids_f, img_ids_f], dim=0))
    comp_rot = mf.pos_embed(torch.cat([txt_ids_f, img_ids_f[edited_ids]], dim=0))
    state_f = {
        "kv_action": "store_full",
        "num_txt": 3,
        "edited_ids_1d": edited_ids,
        "full_concat_rot": full_rot,
        "compact_concat_rot": comp_rot,
    }
    p_dual = _NaiveRegionEFlux2DualProcessor(0, d_blk.attn.processor, state_f)
    p_sing = _NaiveRegionEFlux2SingleProcessor(0, s_blk.attn.processor, state_f)
    with torch.no_grad():
        d_full_i, d_full_t = p_dual(d_blk.attn, img_in, txt_in, image_rotary_emb=full_rot)
        s_in = torch.cat([txt_in, img_in], dim=1)
        s_full = p_sing(s_blk.attn, s_in, image_rotary_emb=full_rot)

        state_f["kv_action"] = "update_local"
        d_loc_i, d_loc_t = p_dual(d_blk.attn, img_in[:, edited_ids, :], txt_in, image_rotary_emb=full_rot)
        assert torch.allclose(d_loc_i, d_full_i[:, edited_ids, :], atol=1e-5, rtol=1e-5)
        assert torch.allclose(d_loc_t, d_full_t, atol=1e-5, rtol=1e-5)

        s_loc_in = torch.cat([txt_in, img_in[:, edited_ids, :]], dim=1)
        s_loc = p_sing(s_blk.attn, s_loc_in, image_rotary_emb=full_rot)
        assert torch.allclose(s_loc[:, :3, :], s_full[:, :3, :], atol=1e-5, rtol=1e-5)
        assert torch.allclose(s_loc[:, 3:, :], s_full[:, 3 + edited_ids, :], atol=1e-5, rtol=1e-5)


def test_public_dataset_loaders_and_h4b_summarizer(tmp_path: Path) -> None:
    def _png_bytes(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, format="PNG")
        return buf.getvalue()

    # 1. MagicBrush synthetic JSON (plus parquet if pyarrow installed)
    mb_dir = tmp_path / "MagicBrush"
    (mb_dir / "imgs").mkdir(parents=True)
    src_p = mb_dir / "imgs" / "src1.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(src_p)
    mb_rows = [
        {"img_id": "101", "turn_index": 2, "instruction": "Turn two edit", "source_img": "imgs/src1.png"},
        {"img_id": "101", "turn_index": 1, "instruction": "Turn one edit", "source_img": "imgs/src1.png"},
        {"img_id": "101", "turn_index": 3, "instruction": "Turn three edit", "source_img": "imgs/src1.png"},
        {"img_id": "999", "turn_index": 1, "instruction": "Single turn skipped", "source_img": "imgs/src1.png"},
    ]
    if importlib.util.find_spec("pyarrow") is not None:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        (mb_dir / "data").mkdir(parents=True)
        pq_rows = [{**r, "source_img": {"bytes": _png_bytes((10, 20, 30))}} for r in mb_rows]
        pq.write_table(pa.Table.from_pylist(pq_rows), mb_dir / "data" / "dev-00000.parquet")
    else:
        (mb_dir / "dev.json").write_text(json.dumps(mb_rows), encoding="utf-8")

    assert find_magicbrush_dataset(mb_dir) == mb_dir.resolve()
    mb_cases = load_magicbrush_sessions(mb_dir, max_sessions=4)
    assert len(mb_cases) == 1
    assert [t["turn_index"] for t in mb_cases[0].turns] == [1, 2, 3]

    # 2. ImgEdit synthetic multiturn JSON
    ie_dir = tmp_path / "ImgEdit"
    (ie_dir / "Benchmark" / "images").mkdir(parents=True)
    Image.new("RGB", (64, 64), (80, 90, 100)).save(ie_dir / "Benchmark" / "images" / "sample.png")
    (ie_dir / "Benchmark" / "multiturn.json").write_text(
        json.dumps([{"id": "sample", "image": "images/sample.png", "edit_type": "add", "turns": ["Add hat", "Make blue"]}]),
        encoding="utf-8",
    )
    assert find_imgedit_dataset(ie_dir) == ie_dir.resolve()
    ie_cases = load_imgedit_sessions(ie_dir, max_sessions=4)
    assert len(ie_cases) == 1
    assert ie_cases[0].session_type == "native_multiturn" and len(ie_cases[0].turns) == 2

    # Missing dir graceful
    assert load_magicbrush_sessions(tmp_path / "nonexistent") == []
    assert load_imgedit_sessions(tmp_path / "nonexistent") == []

    # 3. Summarizer merge test for H4BQ_f36_a + H4BQ_f36_b + H4D
    run_dir = tmp_path / "run_v2_1"
    run_dir.mkdir(parents=True)
    (run_dir / "RUN_PLAN_V2.json").write_text(json.dumps({"host": "test", "mode": "smoke"}), encoding="utf-8")
    for sid, rows in (
        ("H4BQ_f36_a", [{"eval_id": "c1_r1", "case_id": "c1", "category": "multi_object", "arm": "Online-PerRef-AlgoOnly", "psnr": 30.0, "lpips": 0.02, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.25, "e2e_speedup": 1.20, "total_request_s": 10.0, "fallback_mode": "none"}, {"eval_id": "c1_r1", "case_id": "c1", "category": "multi_object", "arm": "RegionE-Safe", "psnr": 25.0, "lpips": 0.06, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.35, "e2e_speedup": 1.30, "total_request_s": 9.2, "fallback_mode": "none"}]),
        ("H4BQ_f36_b", [{"eval_id": "c2_r1", "case_id": "c2", "category": "scene_object", "arm": "Online-PerRef-AlgoOnly", "psnr": 29.0, "lpips": 0.03, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.25, "e2e_speedup": 1.18, "total_request_s": 10.2, "fallback_mode": "none"}, {"eval_id": "c2_r1", "case_id": "c2", "category": "scene_object", "arm": "RegionE-Safe", "psnr": 24.0, "lpips": 0.07, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "delta_min_ref_clip_i": 0.0, "mac_speedup": 1.35, "e2e_speedup": 1.28, "total_request_s": 9.4, "fallback_mode": "none"}]),
    ):
        sdir = run_dir / sid
        sdir.mkdir()
        (sdir / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", "gpu_idx": 0, "wall_seconds": 1.0, "rows": rows}), encoding="utf-8")
    (run_dir / "H4DF").mkdir()
    (run_dir / "H4DF" / "result.json").write_text(
        json.dumps({"shard": "H4DF", "status": "skipped_missing_dataset", "reason": "absent", "gpu_idx": 0, "wall_seconds": 0.1}),
        encoding="utf-8",
    )
    out = summarize_v2_run_directory(run_dir)
    sjson = json.loads(out["summary_json"].read_text(encoding="utf-8"))
    merged = sjson["final36_qwen_h4b_merged"]
    assert merged["n_cases"] == 2 and merged["n_eval_points"] == 2
    assert "Online-PerRef-AlgoOnly_vs_RegionE-Safe" in merged["paired_deltas"]
    assert "H4D: Public Multi-Turn Datasets" in out["summary_md"].read_text(encoding="utf-8")


def test_pick_safe_and_fast_and_qwen_missing_ref_fallback() -> None:
    # 1. Normal safe-pool selection
    normal_rows = [
        {"fresh_ratio": 0.35, "mean_lpips": 0.025, "mean_mac_speedup": 1.15},
        {"fresh_ratio": 0.20, "mean_lpips": 0.042, "mean_mac_speedup": 1.25},
        {"fresh_ratio": 0.10, "mean_lpips": 0.068, "mean_mac_speedup": 1.38},
    ]
    safe_n, fast_n = _pick_safe_and_fast(normal_rows, speed_key="mean_mac_speedup", thresh_key="fresh_ratio")
    assert safe_n["fresh_ratio"] == 0.20
    assert fast_n["fresh_ratio"] == 0.10

    # 2. Infeasible near-tied LPIPS: Safe prefers lower-speedup conservative candidate; Fast stays distinct
    infeasible_rows = [
        {"fresh_ratio": 0.10, "mean_lpips": 0.3836, "mean_mac_speedup": 1.56},
        {"fresh_ratio": 0.35, "mean_lpips": 0.3854, "mean_mac_speedup": 1.39},
    ]
    safe_i, fast_i = _pick_safe_and_fast(infeasible_rows, speed_key="mean_mac_speedup", thresh_key="fresh_ratio")
    assert safe_i["fresh_ratio"] == 0.35
    assert fast_i["fresh_ratio"] == 0.10

    # 3. Qwen late25 fallback with an uncached newly-added ref (score >= 998.0) must never put missing ref in reuse_refs
    q_cfg = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=1,
        probe_layers=(0, 4, 10, 17),
        tau_reuse=0.25,
        tau_fallback=0.50,
        qwen_fallback_mode="late25",
    )
    dec_fb = decide_per_ref_action({0: 0.90, 1: 999.0}, q_cfg)
    assert dec_fb.fallback_mode == "late25"
    assert dec_fb.reuse_refs == (0,)
    assert dec_fb.fresh_refs == (1,)

    dec_ok = decide_per_ref_action({0: 0.10, 1: 999.0}, q_cfg)
    assert dec_ok.fallback_mode == "none"
    assert dec_ok.reuse_refs == (0,)
    assert dec_ok.fresh_refs == (1,)

    dec_all_miss = decide_per_ref_action({0: 999.0, 1: 999.0}, q_cfg)
    assert dec_all_miss.fallback_mode == "full_fresh"
    assert dec_all_miss.reuse_refs == ()
    assert dec_all_miss.fresh_refs == (0, 1)


def test_qwen_single_ref_schedule_and_mutation() -> None:
    nat1 = build_qwen_schedule("Native", 1)
    assert nat1.n_refs == 1
    assert nat1.fresh_refs_for_call(0) == (0,)
    assert nat1.fresh_refs_for_call(55) == (0,)

    late50_1 = build_qwen_schedule("Cross-SameStep-Late50", 1)
    assert late50_1.n_refs == 1
    assert late50_1.actions[14][0][0] == "fresh"
    assert late50_1.actions[15][0][0] == "cross"
    assert late50_1.cross_calls_needed()

    cfg = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=1,
        probe_layers=(0, 4, 10, 17),
        tau_reuse=0.25,
        tau_fallback=0.50,
        qwen_fallback_mode="late25",
        reuse_start_cross=15,
    )
    dec_reuse = decide_per_ref_action({0: 0.12}, cfg)
    assert dec_reuse.fallback_mode == "none" and dec_reuse.reuse_refs == (0,)
    mut_reuse = mutate_qwen_schedule_from_decision(nat1, dec_reuse, cfg)
    assert mut_reuse.actions[14][0][0] == "fresh" and mut_reuse.actions[15][0][0] == "cross"

    dec_late25 = decide_per_ref_action({0: 0.40}, cfg)
    assert dec_late25.fallback_mode == "late25" and dec_late25.reuse_refs == (0,)
    mut_late25 = mutate_qwen_schedule_from_decision(nat1, dec_late25, cfg)
    assert mut_late25.actions[21][0][0] == "fresh" and mut_late25.actions[22][0][0] == "cross"

    with pytest.raises(ValueError):
        build_qwen_schedule("Native", 0)
    with pytest.raises(ValueError):
        build_qwen_schedule("MixedFresh-Ref0Cross-Ref1Fresh-Paired", 1)
    with pytest.raises(ValueError):
        build_qwen_schedule("MixedFresh-Ref0Cross-Ref1Fresh-Late50", 1)


def test_psnr_mse_cluster_ci_and_ortho_hook_features(tmp_path: Path) -> None:
    # 1. summarize_psnr_mse: exact + finite mix must NOT average 999.0 sentinel
    p_mix = summarize_psnr_mse([999.0, 20.0])
    assert p_mix["exact_match_rate"] == 0.5
    assert p_mix["finite_psnr"] == 20.0
    # mean MSE = (0 + 0.01) / 2 = 0.005 -> PSNR = 10*log10(200) = 23.010
    assert p_mix["mse_psnr"] == 23.01

    p_exact = summarize_psnr_mse([999.0, 999.0])
    assert p_exact["mse_psnr"] is None and p_exact["finite_psnr"] is None and p_exact["exact_match_rate"] == 1.0

    # 2. cluster_bootstrap_ci
    c_ci = cluster_bootstrap_ci({"c1": [0.02, 0.02], "c2": [0.04, 0.04], "c3": [0.06, 0.06]})
    assert c_ci["n"] == 6 and c_ci["n_clusters"] == 3
    assert abs(float(c_ci["mean"]) - 0.04) < 1e-9
    assert float(c_ci["ci_low"]) <= float(c_ci["mean"]) <= float(c_ci["ci_high"])

    # 3. BoundedPinnedRingBuffer.release_call + install_qwen_cachedit force_compute_steps / active_sig_fn / on_skip_callback
    rb = BoundedPinnedRingBuffer(max_tokens=16, heads=2, head_dim=16, mode="bf16", n_slots=4, device="cpu")
    dummy_k = torch.randn((1, 8, 2, 16), dtype=torch.bfloat16)
    dummy_v = torch.randn((1, 8, 2, 16), dtype=torch.bfloat16)
    rb.prefetch((7, 1, 0), (dummy_k, dummy_v))
    rb.prefetch((7, 1, 1), (dummy_k, dummy_v))
    rb.prefetch((8, 0, 0), (dummy_k, dummy_v))
    assert rb.release_call(7) == 2
    assert (8, 0, 0) in rb._inflight
    assert rb.release_call(8) == 1

    mq = _make_tiny_qwen()
    hs_q = torch.randn((1, 8 + 8, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 4), (1, 2, 4)]]
    step_box = {"s": 0}
    skips_cb = {"n": 0}

    def _sig() -> tuple[int, ...]:
        return (0, 1) if step_box["s"] < 3 else (1,)

    cfg_comp = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=3, residual_diff_threshold=5.0)
    with torch.no_grad(), install_qwen_cachedit(
        mq,
        cfg_spec=cfg_comp,
        num_steps=6,
        cfg=False,
        force_compute_steps=frozenset({1}),
        active_sig_fn=_sig,
        noisy_token_count_fn=lambda: 8,
        on_skip_callback=lambda: skips_cb.__setitem__("n", skips_cb["n"] + 1),
    ) as st_c:
        for s_i, tv in enumerate((1.0, 0.99, 0.98, 0.97, 0.96, 0.50)):
            step_box["s"] = s_i
            _ = mq(hs_q, enc_q, enc_mask_q, timestep=torch.tensor([tv]), img_shapes=img_shapes_q, return_dict=False)[0]
    # step 0=warmup, step 1=forced full compute, step 2=skip, step 3=sig changed->recompute, step 4=skip, step 5=last step compute
    assert skips_cb["n"] == 2 and st_c.skipped_calls == 2

    # 4. Tar-backed ImgEdit loader
    ie_tar_dir = tmp_path / "ImgEditTar"
    (ie_tar_dir / "Benchmark").mkdir(parents=True)
    buf_png = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 80, 120)).save(buf_png, format="PNG")
    raw_png = buf_png.getvalue()
    with tarfile.open(ie_tar_dir / "Benchmark" / "Benchmark.tar", "w") as tf:
        manifest = json.dumps([{"id": "tar_01", "image": "images/tar_01.png", "edit_type": "add", "turns": ["Add hat", "Add glasses"]}]).encode("utf-8")
        mi = tarfile.TarInfo(name="multiturn.json")
        mi.size = len(manifest)
        tf.addfile(mi, io.BytesIO(manifest))
        ii = tarfile.TarInfo(name="images/tar_01.png")
        ii.size = len(raw_png)
        tf.addfile(ii, io.BytesIO(raw_png))
    tar_cases = load_imgedit_sessions(ie_tar_dir, max_sessions=4)
    assert len(tar_cases) == 1 and tar_cases[0].case_id == "ie_tar_01" and len(tar_cases[0].turns) == 2

    # 5. H1*_cal reuses frozen_calibration_h4b_*.json without loading model weights
    fake_model = tmp_path / "fake_flux2"
    fake_model.mkdir()
    (fake_model / "model_index.json").write_text("{}", encoding="utf-8")
    reuse_root = tmp_path / "reuse_run"
    reuse_root.mkdir()
    cal_src = reuse_root / "frozen_calibration_h4b_flux2.json"
    cal_src.write_text(
        json.dumps(
            {
                "model": "flux2",
                "n_cal_cases": 12,
                "online_cross": {"model": "flux2", "probe_step": 1, "probe_layers": [0, 4], "tau_reuse": 0.25, "tau_fallback": 0.5},
                "strong_within": {"model": "flux2", "mode": "within", "probe_step": 1, "probe_layers": [0, 4], "tau_reuse": 0.25, "tau_fallback": 0.5},
                "teacache": {"safe_thresh": 0.15, "fast_thresh": 0.3},
            }
        ),
        encoding="utf-8",
    )
    h1_out = run_h1_shard(
        {
            "shard_id": "H1F_cal",
            "model": "flux2",
            "phase": "cal",
            "mode": "formal",
            "gpu_idx": 0,
            "flux2_model": str(fake_model),
            "out_dir": str(reuse_root / "H1F_cal"),
            "results_root": str(reuse_root),
        }
    )
    assert h1_out["status"] == "ok" and h1_out["reused_from"] == str(cal_src)
    assert (reuse_root / "frozen_calibration_flux2.json").is_file()

    # 6. Retroactive summarize_v2_run_directory fixes 999.0 PSNR & renders H5 sections
    leg_dir = tmp_path / "legacy_run"
    for sid in ("H4DF", "H5Q_probe", "H5F_scale"):
        (leg_dir / sid).mkdir(parents=True)
    (leg_dir / "RUN_PLAN_V2.json").write_text(json.dumps({"host": "test", "mode": "formal"}), encoding="utf-8")
    (leg_dir / "H4DF" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H4DF",
                "status": "ok",
                "datasets_found": ["MagicBrush"],
                "gpu_idx": 0,
                "wall_seconds": 1.0,
                "rows": [
                    {"dataset": "MagicBrush", "protocol": "FixedOrig-MultiRound", "arm": "Native", "mean_psnr": 999.0, "mean_lpips": 0.0, "amortized_speedup": 1.0},
                    {"dataset": "MagicBrush", "protocol": "FixedOrig-MultiRound", "arm": "Online-PerRef-FullSystem", "mean_psnr": 999.0, "mean_lpips": 0.0, "amortized_speedup": 1.04},
                    {"dataset": "MagicBrush", "protocol": "FixedOrig-MultiRound", "arm": "TeaCache-Safe", "mean_psnr": 20.0, "mean_lpips": 0.05, "amortized_speedup": 1.15},
                ],
            }
        ),
        encoding="utf-8",
    )
    h5p_rows = [
        {"eval_id": "c1_p1", "case_id": "c1", "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "mac_speedup": 1.0, "denoise_speedup": 1.0, "e2e_speedup": 1.0, "total_request_s": 30.0, "fallback_mode": "full_fresh", "reuse_refs": []},
        {"eval_id": "c1_p1", "case_id": "c1", "arm": "CacheDiT-Safe", "psnr": 30.0, "mse": 0.001, "lpips": 0.04, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "mac_speedup": 1.3, "denoise_speedup": 1.31, "e2e_speedup": 1.29, "total_request_s": 23.2, "fallback_mode": "none", "cachedit_skip_rate": 0.25},
        {"eval_id": "c1_p1", "case_id": "c1", "arm": "Online-PerRef-FullSystem", "psnr": 31.0, "mse": 0.00079, "lpips": 0.03, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "mac_speedup": 1.2, "denoise_speedup": 1.22, "e2e_speedup": 1.20, "total_request_s": 25.0, "fallback_mode": "none", "reuse_refs": [0]},
        {"eval_id": "c1_p1", "case_id": "c1", "arm": "Combined-Online+CacheDiT", "psnr": 29.5, "mse": 0.00112, "lpips": 0.042, "delta_clip_t": 0.0, "delta_mean_ref_clip_i": 0.0, "mac_speedup": 1.56, "denoise_speedup": 1.55, "e2e_speedup": 1.48, "total_request_s": 20.2, "fallback_mode": "none", "reuse_refs": [0], "cachedit_skip_rate": 0.25},
    ]
    h5p_agg = _aggregate_ortho_rows(h5p_rows)
    assert h5p_agg["go_no_go"]["combined_decision_match_rate"] == 1.0
    assert h5p_agg["go_no_go"]["combined_beats_cachedit_e2e"] is True
    (leg_dir / "H5Q_probe" / "result.json").write_text(
        json.dumps({"shard": "H5Q_probe", "status": "ok", "gpu_idx": 0, "wall_seconds": 1.0, "teacache_conservative_cal": {"conservative_thresh": 0.05}, **h5p_agg}),
        encoding="utf-8",
    )
    (leg_dir / "H5F_scale" / "result.json").write_text(
        json.dumps({"shard": "H5F_scale", "status": "ok", "gpu_idx": 1, "wall_seconds": 1.0, "rows": [{"resolution": 512, "k_refs": 2, "case_id": "dev_k2", "arm": "Online-PerRef-FullSystem", "psnr": 32.0, "exact_match": False, "lpips": 0.015, "total_request_s": 1.0, "denoise_speedup": 1.4, "e2e_speedup": 1.35, "fallback_mode": "none", "h2d_mib": 120.0}]}),
        encoding="utf-8",
    )
    sum_out = summarize_v2_run_directory(leg_dir)
    md_txt = sum_out["summary_md"].read_text(encoding="utf-8")
    assert "999.0" not in md_txt
    assert "H5Q_probe" in md_txt and "H5F_scale" in md_txt and "MSE-PSNR" in md_txt


def test_resume_never_skips_incomplete_or_interrupted_shard_dirs(tmp_path: Path, monkeypatch, capsys) -> None:
    import h20_suite.run_h20_v2 as run_h20_v2
    from h20_suite.common import clear_stale_shard_markers, is_completed_shard_result, write_shard_outputs

    monkeypatch.setenv("TMPDIR", str(tmp_path / "locks"))
    run_dir = tmp_path / "run"

    # H0: properly completed atomic shard output -> skipped on resume
    write_shard_outputs(
        run_dir / "H0",
        {"shard": "H0", "status": "ok", "mode": "formal", "wall_seconds": 12.5, "finished_at": "2026-12-19T00:00:00Z"},
        "# H0 Done\n",
    )
    # H3FF: directory exists from interrupted/failed run without result.json -> must re-run
    h3ff_dir = run_dir / "H3FF"
    h3ff_dir.mkdir(parents=True)
    (h3ff_dir / "shard_config.json").write_text('{"shard": "H3FF"}\n', encoding="utf-8")
    (h3ff_dir / "DEVICE.json").write_text('{"gpu_index": 4}\n', encoding="utf-8")
    (h3ff_dir / "RESOURCE_RELEASE.json").write_text('{"status": "error"}\n', encoding="utf-8")

    # H3FQ_a: truncated/corrupt result.json -> must re-run
    (run_dir / "H3FQ_a").mkdir(parents=True)
    (run_dir / "H3FQ_a" / "result.json").write_text('{"shard": "H3FQ_a", "status":', encoding="utf-8")

    # H1Q: failed result.json -> must re-run
    (run_dir / "H1Q").mkdir(parents=True)
    (run_dir / "H1Q" / "result.json").write_text(
        json.dumps({"shard": "H1Q", "status": "failed", "mode": "formal", "finished_at": "2026-12-19T00:00:00Z"}),
        encoding="utf-8",
    )

    # H2Q: smoke run cannot satisfy formal resume -> must re-run
    write_shard_outputs(
        run_dir / "H2Q",
        {"shard": "H2Q", "status": "ok", "mode": "smoke", "wall_seconds": 1.0, "finished_at": "2026-12-19T00:00:00Z"},
        "# H2Q Smoke\n",
    )

    # H1F: status=ok but missing SUMMARY.md -> must re-run
    (run_dir / "H1F").mkdir(parents=True)
    (run_dir / "H1F" / "result.json").write_text(
        json.dumps({"shard": "H1F", "status": "ok", "mode": "formal", "finished_at": "2026-12-19T00:00:00Z"}),
        encoding="utf-8",
    )

    # H2F: mismatched declared shard ID -> must re-run
    write_shard_outputs(
        run_dir / "H2F",
        {"shard": "WRONG", "status": "ok", "mode": "formal", "wall_seconds": 1.0, "finished_at": "2026-12-19T00:00:00Z"},
        "# H2F\n",
    )

    assert is_completed_shard_result(run_dir, "H0", expected_mode="formal") == (True, "completed_ok")
    assert is_completed_shard_result(run_dir, "H3FF", expected_mode="formal") == (False, "incomplete_dir_no_result_json")
    assert is_completed_shard_result(run_dir, "H3FQ_a", expected_mode="formal") == (False, "corrupt_result_json")
    assert is_completed_shard_result(run_dir, "H1Q", expected_mode="formal") == (False, "status='failed'")
    assert is_completed_shard_result(run_dir, "H2Q", expected_mode="formal")[0] is False
    assert is_completed_shard_result(run_dir, "H1F", expected_mode="formal") == (False, "missing_summary_md")
    assert is_completed_shard_result(run_dir, "H2F", expected_mode="formal")[0] is False

    monkeypatch.setattr(
        run_h20_v2,
        "list_gpus",
        lambda: [{"index": 0, "name": "H20", "uuid": "GPU-0000", "memory_used_mib": 10, "memory_total_mib": 96000}],
    )
    rc = run_h20_v2.main(
        [
            "--dry-run",
            "--mode",
            "formal",
            "--resume",
            str(run_dir),
            "--shards",
            "H0",
            "H3FF",
            "H3FQ_a",
            "H1Q",
            "H2Q",
            "H1F",
            "H2F",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["skipped_resume"] == ["H0"]
    assert plan["stage1_todo"] == []
    assert plan["stage2_todo"] == ["H3FQ_a", "H2Q", "H1Q", "H3FF", "H2F", "H1F"]

    clear_stale_shard_markers(h3ff_dir)
    assert (h3ff_dir / "shard_config.json").is_file()
    assert not (h3ff_dir / "RESOURCE_RELEASE.json").exists()
    assert not (h3ff_dir / "result.json").exists()


def test_final36_acquires_gpulease_before_vlm_judge_and_closes_inside_lease(tmp_path: Path, monkeypatch) -> None:
    import h20_suite.h3_system_ortho_finaltest as h3

    events: list[str] = []

    class FakeLease:
        def __init__(self, gpu_idx: int, out_dir: Path, **kwargs) -> None:
            self.gpu_idx = gpu_idx
            self.torch_device = "cpu"

        def __enter__(self) -> FakeLease:
            events.append("lease_enter")
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            events.append("lease_exit")

    class FakeJudge:
        def __init__(self, model_dir=None, *, enabled: bool = False, device: str = "cuda:0") -> None:
            events.append(f"vlm_init:{device}")
            self.available = bool(enabled)
            self.error = None

        def close(self) -> None:
            events.append("vlm_close")

    cal_path = tmp_path / "frozen_calibration_flux2.json"
    cal_path.write_text(
        json.dumps(
            {
                "online_cross": {"model": "flux2", "probe_step": 1, "probe_layers": [0, 4], "tau_reuse": 0.25, "tau_fallback": 0.5},
                "strong_within": {"model": "flux2", "mode": "within", "probe_step": 1, "probe_layers": [0, 4], "tau_reuse": 0.25, "tau_fallback": 0.5},
                "teacache": {"safe_thresh": 0.15, "fast_thresh": 0.3, "coefficients": [1.0, 0.0]},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(h3, "GpuLease", FakeLease)
    monkeypatch.setattr(h3, "OfflineVlmEditJudge", FakeJudge)
    monkeypatch.setattr(h3, "find_flux2_model", lambda *_a, **_k: tmp_path)
    monkeypatch.setattr(h3, "load_multiref_bundle", lambda *_a, **_k: {"cases": [{"id": "c0", "p1_prompt": "p1"}]})
    monkeypatch.setattr(h3, "OfflineLpipsMetric", lambda *a, **k: None)
    monkeypatch.setattr(h3, "OfflineClipImageMetric", lambda *a, **k: None)
    monkeypatch.setattr(h3, "clean_cuda", lambda *_a, **_k: None)

    def _stop_after_vlm_load(*_a, **_k):
        raise RuntimeError("stop_after_vlm_load")

    monkeypatch.setattr(h3, "load_flux2_pipeline", _stop_after_vlm_load)

    with pytest.raises(RuntimeError, match="stop_after_vlm_load"):
        h3._run_final36(
            {
                "shard_id": "H3FF",
                "model": "flux2",
                "out_dir": str(tmp_path / "H3FF"),
                "results_root": str(tmp_path),
                "calibration_path": str(cal_path),
                "gpu_idx": 0,
                "mode": "smoke",
                "enable_vlm_judge": True,
            }
        )

    assert events == ["lease_enter", "vlm_init:cpu", "vlm_close", "lease_exit"]


def test_gpulease_lock_first_retry_and_select_idle_gpus_lock_check(tmp_path: Path, monkeypatch) -> None:
    import h20_suite.env_paths as env_paths

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    readings = iter(
        [
            {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 10, "memory_total_mib": 96000},
            {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 16148, "memory_total_mib": 96000},
            {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 10, "memory_total_mib": 96000},
            {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 10, "memory_total_mib": 96000},
            {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 10, "memory_total_mib": 96000},
        ]
    )
    monkeypatch.setattr(env_paths, "nvidia_smi_query", lambda idx: next(readings))

    inv = [
        {"index": 0, "name": "H20", "uuid": "GPU-0", "memory_used_mib": 0},
        {"index": 1, "name": "H20", "uuid": "GPU-1", "memory_used_mib": 0},
    ]

    with env_paths.GpuLease(0, tmp_path / "out1", wait_timeout_s=2.0, poll_interval_s=0.05) as lease:
        assert lease.info_before["memory_used_mib"] == 10
        assert env_paths.is_gpu_lock_free(0) is False
        assert env_paths.select_idle_gpus("auto", max_used_mib=1024, gpus_inventory=inv, check_lock=True, env={}) == [1]
        with pytest.raises(RuntimeError, match="GPU lock"):
            with env_paths.GpuLease(0, tmp_path / "out2", wait_timeout_s=0.0):
                pass

    assert env_paths.is_gpu_lock_free(0) is True


def test_qwen_probee_retired_refs_no_ring_buffer_exhaustion() -> None:
    from types import SimpleNamespace

    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel

    from h20_suite.fused_int8_rope import encode_pre_rope_grouped_int8
    from h20_suite.qwen_runtime import PerRefQwenSCARuntime, PreRopeQwenKVBank, _QwenRunCtx

    torch.manual_seed(0)
    mq = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=3,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=32,
        guidance_embeds=False,
        axes_dims_rope=(8, 12, 12),
        zero_cond_t=True,
    ).to(torch.bfloat16)
    mq.eval()

    sched = build_qwen_schedule("Cross-SameStep-R1", 2, steps=12, branches=2, retire_steps_by_ref={1: 4})
    # Populate Cross-SameStep schedule explicitly for short 12-step test (steps 1..11)
    actions = [[["fresh", "fresh"] for _ in range(2)] for _ in range(12)]
    origins = [[[None, None] for _ in range(2)] for _ in range(12)]
    for s in range(1, 12):
        for b in range(2):
            for k in range(2):
                actions[s][b][k] = "cross"
                origins[s][b][k] = s
    sched = sched.__class__(
        name="Cross-12Step-ProbeE",
        steps=12,
        branches=2,
        n_refs=2,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        retire_steps_by_ref=((1, 4),),
    )

    bank = PreRopeQwenKVBank(payload_dtype="int8", group_size=32, pin_memory=False, packed_int8=True, group_sizes=[4, 4, 4], n_layers=3)
    for call_id in range(2, 24):
        for l_i in range(3):
            for rk in range(2):
                k_t = torch.randn((1, 4, 2, 32), dtype=torch.bfloat16)
                v_t = torch.randn((1, 4, 2, 32), dtype=torch.bfloat16)
                pkt = encode_pre_rope_grouped_int8(k_t, v_t, layout="qwen", group_size=32).pack_contiguous(pin_memory=False)
                bank.entries[(call_id, l_i, rk)] = pkt

    rt = PerRefQwenSCARuntime(SimpleNamespace(transformer=mq), height=64, width=64, cfg=4.0)
    ctx = _QwenRunCtx(
        schedule=sched,
        supply_mode="async_h2d_int8",
        cross_bank=bank,
        capture_bank=None,
        capture_calls=frozenset(),
        use_triton=False,
        packed_int8=True,
        max_n_text=5,
    )
    hs_q = torch.randn((1, 12, 16), dtype=torch.bfloat16)
    enc_q = torch.randn((1, 5, 32), dtype=torch.bfloat16)
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]

    with torch.no_grad(), rt._installed(ctx):
        for s in range(12):
            tv = torch.tensor([max(0.05, 1.0 - s * 0.08)])
            for _br in range(2):
                out = mq(
                    hidden_states=hs_q,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=tv,
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
                assert torch.isfinite(out).all()
                if ctx.ring_buf is not None:
                    assert len(ctx.ring_buf._inflight) == 0


def test_online_observer_and_runtime_reject_swapped_mismatched_ref_lengths() -> None:
    from h20_suite.flux2_runtime import Flux2PreRopeStepBank, _sanitize_flux2_decision_against_bank
    from h20_suite.fused_int8_rope import encode_pre_rope_grouped_int8
    from h20_suite.online_selector import GpuOnlineDriftObserver, GpuSketchBank, OnlineDecision
    from h20_suite.qwen_runtime import PreRopeQwenKVBank, _sanitize_qwen_decision_against_bank
    from h20_suite.v2_helpers import remap_kv_bank_refs, remap_sketch_bank_refs

    torch.manual_seed(3)
    # Case A: mismatched sequence length at ref 1 (36 in bank vs 28 current) must score 999.0 & remain fresh even in Qwen late25
    sk0 = GpuSketchBank(probe_step=4, probe_layers=(0,), pool_stride=4, n_refs=2)
    k0_ref = torch.randn((1, 32, 2, 32), dtype=torch.bfloat16)
    k1_ref = torch.randn((1, 36, 2, 32), dtype=torch.bfloat16)
    sk0.put_from_device(0, 0, k0_ref)
    sk0.put_from_device(0, 1, k1_ref)

    cfg_q = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=4,
        probe_layers=(0,),
        tau_reuse=0.10,
        tau_fallback=0.20,
        qwen_fallback_mode="late25",
    )
    obs = GpuOnlineDriftObserver(cfg_q, n_refs=2, sketch_banks=[sk0], device="cpu")
    obs.observe_layer(0, 0, k0_ref + 2.0 * torch.randn_like(k0_ref))  # high drift -> forces late25 fallback
    obs.observe_layer(0, 1, torch.randn((1, 28, 2, 32), dtype=torch.bfloat16))  # mismatched seq len
    dec = obs.finalize_and_decide()
    assert dec.per_ref_scores[1] == 999.0
    assert dec.fallback_mode == "late25"
    assert dec.reuse_refs == (0,)
    assert dec.fresh_refs == (1,)

    # Case B: S3 Swap filter via remap_kv_bank_refs + remap_sketch_bank_refs leaves original bank0/sk0 intact
    pkt0 = encode_pre_rope_grouped_int8(k0_ref, k0_ref, layout="qwen", group_size=32)
    pkt1 = encode_pre_rope_grouped_int8(torch.randn((1, 32, 2, 32), dtype=torch.bfloat16), k0_ref, layout="qwen", group_size=32)
    bank_orig = PreRopeQwenKVBank(payload_dtype="int8", group_size=32, pin_memory=False)
    bank_orig.entries[(30, 0, 0)] = pkt0
    bank_orig.entries[(30, 0, 1)] = pkt1

    for sw_idx, keep_idx in ((1, 0), (0, 1)):
        unchanged_map = {keep_idx: keep_idx}
        bank_sw = remap_kv_bank_refs(bank_orig, unchanged_map)
        sk_sw = remap_sketch_bank_refs(sk0, unchanged_map)
        obs_sw = GpuOnlineDriftObserver(cfg_q, n_refs=2, sketch_banks=[sk_sw], device="cpu")
        if keep_idx == 0:
            obs_sw.observe_layer(0, 0, k0_ref + 0.01 * torch.randn_like(k0_ref))
            obs_sw.observe_layer(0, 1, torch.randn((1, 36, 2, 32), dtype=torch.bfloat16))
        else:
            obs_sw.observe_layer(0, 0, torch.randn((1, 32, 2, 32), dtype=torch.bfloat16))
            obs_sw.observe_layer(0, 1, k1_ref + 0.01 * torch.randn_like(k1_ref))
        dec_sw = obs_sw.finalize_and_decide()
        assert dec_sw.per_ref_scores[sw_idx] == 999.0
        assert sw_idx not in dec_sw.reuse_refs
        bank_sw.clear()
        sk_sw.clear()
    assert (30, 0, 0) in bank_orig.entries and (30, 0, 1) in bank_orig.entries
    assert (0, 0) in sk0.entries and (0, 1) in sk0.entries

    # Case C: Runtime decision-against-bank sanity guards for Qwen and FLUX.2
    bad_dec = OnlineDecision(
        per_ref_scores={0: 0.05, 1: 0.15},
        sensitive_ref=1,
        heterogeneity_ratio=3.0,
        reuse_refs=(0, 1),
        fresh_refs=(),
        fallback_mode="late25",
    )
    pkt1_1040 = encode_pre_rope_grouped_int8(
        torch.randn((1, 40, 2, 32), dtype=torch.bfloat16),
        torch.randn((1, 40, 2, 32), dtype=torch.bfloat16),
        layout="qwen",
        group_size=32,
    )
    bank_orig.entries[(30, 0, 1)] = pkt1_1040
    san_q = _sanitize_qwen_decision_against_bank(bad_dec, bank_orig, [32, 32, 28], "cross")
    assert san_q.reuse_refs == (0,) and san_q.fresh_refs == (1,) and san_q.fallback_mode == "late25"
    san_q_all_bad = _sanitize_qwen_decision_against_bank(bad_dec, bank_orig, [32, 20, 28], "cross")
    assert san_q_all_bad.reuse_refs == () and san_q_all_bad.fresh_refs == (0, 1) and san_q_all_bad.fallback_mode == "full_fresh"

    fbank = Flux2PreRopeStepBank(payload_dtype="int8", group_size=32, pin_memory=False)
    fbank.entries[(2, 0, 0)] = pkt0
    fbank.entries[(2, 0, 1)] = pkt1_1040
    san_f = _sanitize_flux2_decision_against_bank(bad_dec, fbank, [32, 28], "cross")
    assert san_f.reuse_refs == (0,) and san_f.fresh_refs == (1,)
    san_f_empty = _sanitize_flux2_decision_against_bank(bad_dec, fbank, [20, 28], "cross")
    assert san_f_empty.reuse_refs == () and san_f_empty.fallback_mode == "full_fresh"
