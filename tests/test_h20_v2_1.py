# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase-2.1 (v2.1) naive baselines (Cache-DiT, ToCa, RegionE), public datasets, and summarizer."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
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
from h20_suite.h4_naive_baselines import _pick_safe_and_fast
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
