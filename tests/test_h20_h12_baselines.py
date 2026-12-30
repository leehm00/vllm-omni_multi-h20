# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit & regression tests for H12 native-resolution baselines, Qwen-Image-2.1 mock, and summarizers."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite import run_h20_v2
from h20_suite.cacheedit_baseline import (
    CacheEditConfig,
    CacheEditRoundCache,
    compute_earr_edit_mask,
    compute_ghosting_boundary_l1,
    estimate_acache_bytes,
    install_qwen_cacheedit,
    run_qwen_cacheedit_pair,
)
from h20_suite.common import load_multiref_bundle
from h20_suite.env_paths import verify_native_assets
from h20_suite.flux2_runtime import estimate_flux2_macs
from h20_suite.fused_int8_rope import encode_pre_rope_grouped_int8
from h20_suite.metrics import rgb_sha256
from h20_suite.native_resolution import (
    align_native_wh,
    resolve_case_images_for_mode,
    resolve_native_canvas,
)
from h20_suite.qwen21_runtime import (
    Qwen21PrefixKVBank,
    Qwen21Runtime,
    _inspect_qwen21_transformer_layout,
    check_qwen21_runtime_support,
    make_tiny_qwen21_mock_pipeline,
    run_qwen21_prompt_change_pair,
    run_qwen21_swap_prefix_probe,
)
from h20_suite.refadapt_baseline import (
    RefAdaptConfig,
    _compute_qwen_refadapt_macs,
    install_flux2_refadapt,
    install_qwen_refadapt,
    run_flux2_refadapt,
)
from h20_suite.topi_baseline import (
    ToPiConfig,
    compute_chunked_attn_ref_stats,
    install_flux2_topi_probe,
    install_qwen_topi_slice_hook,
    measure_flux2_layer_sensitivities,
    measure_qwen_layer_sensitivities,
    run_flux2_topi,
    run_qwen_topi_step_wrapper,
    select_topi_keep_indices,
    select_uniform_downsample_indices,
)
from scripts.build_native_assets import build_native_bundle, verify_native_bundle
from scripts.summarize_h20_v2 import _normalise_model_name, summarize_v2_run_directory


def _make_tiny_qwen(*, head_dim: int = 16, dtype: torch.dtype = torch.float32) -> QwenImageTransformer2DModel:
    torch.manual_seed(0)
    axes = (4, 6, 6) if head_dim == 16 else (8, 12, 12)
    m = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=3,
        attention_head_dim=head_dim,
        num_attention_heads=2,
        joint_attention_dim=32,
        guidance_embeds=False,
        axes_dims_rope=axes,
        zero_cond_t=True,
    ).to(dtype=dtype)
    m.eval()
    return m


def _make_tiny_flux2(*, head_dim: int = 16, dtype: torch.dtype = torch.float32) -> Flux2Transformer2DModel:
    torch.manual_seed(0)
    axes = (4, 4, 4, 4) if head_dim == 16 else (8, 8, 8, 8)
    m = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=head_dim,
        num_attention_heads=2,
        joint_attention_dim=32,
        timestep_guidance_channels=16,
        mlp_ratio=2.0,
        axes_dims_rope=axes,
        guidance_embeds=False,
    ).to(dtype=dtype)
    m.eval()
    return m


def _make_flux2_img_ids(n_noisy: int = 4, ref_lens: tuple[int, ...] = (4, 4)) -> torch.Tensor:
    total = n_noisy + sum(ref_lens)
    img_ids = torch.zeros((1, total, 4), dtype=torch.long)
    for idx in range(n_noisy):
        r, c = divmod(idx, 2)
        img_ids[0, idx, 1] = r
        img_ids[0, idx, 2] = c
    offset = n_noisy
    for rk, rlen in enumerate(ref_lens):
        t_id = 10 * (rk + 1)
        for idx in range(rlen):
            r, c = divmod(idx, 2)
            img_ids[0, offset + idx, 0] = t_id
            img_ids[0, offset + idx, 1] = r
            img_ids[0, offset + idx, 2] = c
        offset += rlen
    return img_ids


def _make_solid_rgb(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, color)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Native Resolution & Asset Extraction
# ---------------------------------------------------------------------------


def test_native_resolution_helpers_and_no_512_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert align_native_wh(682, 1024, multiple_of=32, max_area=None) == (672, 1024)
    assert align_native_wh(1024, 682, multiple_of=32, max_area=None) == (1024, 672)

    w_p, h_p = align_native_wh(682, 1024, multiple_of=32, max_area=None)
    assert w_p * h_p > 512 * 512 and max(w_p, h_p) == 1024

    img0 = _make_solid_rgb((682, 1024), (20, 40, 60))
    img1 = _make_solid_rgb((800, 600), (120, 140, 160))
    assert resolve_native_canvas([img0, img1], multiple_of=32, max_area=None) == (672, 1024)
    assert resolve_native_canvas([img1, img0], multiple_of=32, max_area=None) == (800, 608)

    case = {
        "id": "case_0",
        "native_resolution_source": "unit_test",
        "images": [
            {"image": img0, "rgb_sha": rgb_sha256(img0)},
            {"image": img1, "rgb_sha": rgb_sha256(img1)},
        ],
    }
    imgs, hashes, th, tw, geom = resolve_case_images_for_mode(case, resolution_mode="native")
    assert imgs[0] is img0 and imgs[1] is img1
    assert imgs[0].size == (682, 1024) and imgs[1].size == (800, 600)
    assert hashes == [rgb_sha256(img0), rgb_sha256(img1)]
    assert (th, tw) == (1024, 672)
    assert geom["resolution_mode"] == "native"
    assert geom["orig_ref_sizes"] == [[682, 1024], [800, 600]]
    assert geom["aligned_ref_sizes"] == [[672, 1024], [800, 608]]

    # Zero silent fallback to 512^2 when both native bundle and OmniContext are missing
    cal_dir = tmp_path / "multiref_cal12"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "REGISTRATION.json").write_text(json.dumps({"cases": []}), encoding="utf-8")
    monkeypatch.setattr("h20_suite.common.find_omnicontext_dataset", lambda _override=None: None)
    with pytest.raises(FileNotFoundError, match=r"Refusing to fall back to 512\^2"):
        load_multiref_bundle(
            "multiref_cal12",
            assets_root=tmp_path,
            resolution_mode="native",
            omnicontext_dir=tmp_path / "missing",
        )


def test_build_and_verify_native_bundle_and_repo_cal12_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build synthetic OmniContext Arrow shard + frozen source registration
    img0 = Image.fromarray(np.full((700, 682, 3), 77, dtype=np.uint8))
    img1 = Image.fromarray(np.full((520, 900, 3), 155, dtype=np.uint8))
    b0 = _png_bytes(img0)
    b1 = _png_bytes(img1)

    omni_dir = tmp_path / "omnicontext"
    omni_dir.mkdir(parents=True, exist_ok=True)
    arrow_name = "data-00000-of-00001.arrow"
    arrow_path = omni_dir / arrow_name
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        tbl = pa.table(
            {
                "key": ["k_000"],
                "input_images": [[{"bytes": b0}, {"bytes": b1}]],
            }
        )
        with ipc.new_stream(arrow_path, tbl.schema) as writer:
            writer.write_table(tbl)
    except ImportError:
        arrow_path.write_bytes(b"synthetic-arrow-placeholder")
        monkeypatch.setattr(
            "scripts.build_native_assets._read_arrow_rows",
            lambda _ap, _rows: {0: {"key": "k_000", "input_images": [{"bytes": b0}, {"bytes": b1}]}},
        )

    import hashlib

    src_assets = tmp_path / "src_assets"
    cal_src = src_assets / "multiref_cal12"
    cal_src.mkdir(parents=True, exist_ok=True)
    src_reg = {
        "schema": "multiref_v2",
        "split": "cal12",
        "cases": [
            {
                "id": "case_0",
                "key": "k_000",
                "arrow_file": arrow_name,
                "row_idx": 0,
                "images": [
                    {
                        "ref_idx": 0,
                        "path": "inputs/case_0_ref0.png",
                        "original_size": [682, 700],
                        "original_sha256": hashlib.sha256(b0).hexdigest(),
                        "original_rgb_sha256": rgb_sha256(img0),
                    },
                    {
                        "ref_idx": 1,
                        "path": "inputs/case_0_ref1.png",
                        "original_size": [900, 520],
                        "original_sha256": hashlib.sha256(b1).hexdigest(),
                        "original_rgb_sha256": rgb_sha256(img1),
                    },
                ],
            }
        ],
    }
    (cal_src / "REGISTRATION.json").write_text(json.dumps(src_reg, indent=2), encoding="utf-8")

    out_assets = tmp_path / "out_assets"
    built = build_native_bundle(
        "multiref_cal12",
        omnicontext_dir=omni_dir,
        src_assets_root=src_assets,
        out_root=out_assets,
    )
    assert built["files_written"] == 2
    native_dir = out_assets / "multiref_cal12_native"
    ver = verify_native_bundle(native_dir)
    assert ver["files_verified"] == 2
    assert ver["cases"] == 1

    # Corrupt PNG -> SHA-256 mismatch must fail loudly
    corrupt_path = native_dir / "inputs" / "case_0_ref0.png"
    corrupt_path.write_bytes(corrupt_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_native_bundle(native_dir)

    # Verify checked-in repo multiref_cal12_native if materialized
    repo_native_reg = REPO_ROOT / "assets" / "multiref_cal12_native" / "REGISTRATION.json"
    if repo_native_reg.is_file():
        bundle = load_multiref_bundle("multiref_cal12", resolution_mode="native")
        assert bundle["native_resolution_source"] == "native_assets_dir"
        assert len(bundle["cases"]) >= 1
        assert any(max(im["image"].size) > 640 for c in bundle["cases"] for im in c["images"])
        nver = verify_native_assets(REPO_ROOT / "assets", splits=("multiref_cal12_native",))
        assert nver["bundles"]["multiref_cal12_native"]["available"] is True
        assert nver["verified_files"] >= 1


# ---------------------------------------------------------------------------
# 2. RefAdapt-DiT Tests (Tiny Qwen zero_cond_t=True + Tiny FLUX.2)
# ---------------------------------------------------------------------------


def test_refadapt_parity_adaptive_reuse_and_restore_qwen_and_flux2() -> None:
    mq = _make_tiny_qwen()
    orig_q_fwd = mq.forward
    orig_q_blk_fwds = [b.forward for b in mq.transformer_blocks]
    orig_q_procs = [b.attn.processor for b in mq.transformer_blocks]

    hs_q = torch.randn((1, 12, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]
    t_steps = [1.0, 0.90, 0.80, 0.70]

    with torch.no_grad():
        refs_q = [
            mq(
                hidden_states=hs_q,
                encoder_hidden_states=enc_q,
                encoder_hidden_states_mask=enc_mask_q,
                timestep=torch.tensor([tv]),
                img_shapes=img_shapes_q,
                return_dict=False,
            )[0]
            for tv in t_steps
        ]

        # Full-step / theta=0.0 parity
        cfg_zero = RefAdaptConfig(theta=0.0, warmup_steps=1, max_cache_age=6)
        with install_qwen_refadapt(mq, cfg=cfg_zero, num_steps=4, cfg_branches=1) as st0:
            for s, tv in enumerate(t_steps):
                out = mq(
                    hidden_states=hs_q,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv]),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
                assert torch.allclose(out, refs_q[s], atol=1e-5, rtol=1e-5)
        assert st0.reused_layer_frac == 0.0
        assert st0.mechanism_valid is True
        assert mq.forward == orig_q_fwd
        assert [b.forward for b in mq.transformer_blocks] == orig_q_blk_fwds
        assert [b.attn.processor for b in mq.transformer_blocks] == orig_q_procs
        assert len(mq._forward_pre_hooks) == 0

        # Moderate/high theta triggers adaptive reuse + MAC speedup > 1.0 + monotone cutoffs
        cfg_adapt = RefAdaptConfig(theta=5.0, warmup_steps=1, max_cache_age=6)
        with install_qwen_refadapt(mq, cfg=cfg_adapt, num_steps=4, cfg_branches=1) as st_a:
            for tv in t_steps:
                out = mq(
                    hidden_states=hs_q,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv]),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
                assert torch.isfinite(out).all()
        nat_mac_q, meth_mac_q = _compute_qwen_refadapt_macs(mq, st_a)
        assert st_a.reused_layer_frac > 0.0
        assert nat_mac_q / meth_mac_q > 1.0
        assert st_a.mechanism_valid is True
        assert len(st_a.per_step_cutoffs) == 4
        assert st_a.per_step_cutoffs[0] == 0 and any(c > 0 for c in st_a.per_step_cutoffs[1:])

    # Tiny FLUX.2
    mf = _make_tiny_flux2()
    orig_f_fwd = mf.forward
    orig_f_dual = [b.forward for b in mf.transformer_blocks]
    orig_f_single = [b.forward for b in mf.single_transformer_blocks]
    orig_f_dprocs = [b.attn.processor for b in mf.transformer_blocks]
    orig_f_sprocs = [b.attn.processor for b in mf.single_transformer_blocks]

    hs_f = torch.randn((1, 12, 16))
    enc_f = torch.randn((1, 5, 32))
    img_ids_f = _make_flux2_img_ids(n_noisy=4, ref_lens=(4, 4))
    txt_ids_f = torch.zeros((1, 5, 4), dtype=torch.long)

    with torch.no_grad():
        refs_f = [
            mf(
                hidden_states=hs_f,
                encoder_hidden_states=enc_f,
                timestep=torch.tensor([tv]),
                img_ids=img_ids_f,
                txt_ids=txt_ids_f,
                return_dict=False,
            )[0]
            for tv in t_steps
        ]

        cfg_f0 = RefAdaptConfig(theta=0.0, warmup_steps=1, max_cache_age=6)
        with install_flux2_refadapt(mf, cfg=cfg_f0, num_steps=4, n_noisy=4, ref_sizes=(4, 4)) as st_f0:
            for s, tv in enumerate(t_steps):
                out_f = mf(
                    hidden_states=hs_f,
                    encoder_hidden_states=enc_f,
                    timestep=torch.tensor([tv]),
                    img_ids=img_ids_f,
                    txt_ids=txt_ids_f,
                    return_dict=False,
                )[0]
                assert torch.allclose(out_f, refs_f[s], atol=1e-5, rtol=1e-5)
        assert st_f0.reused_layer_frac == 0.0
        assert st_f0.mechanism_valid is True
        assert mf.forward == orig_f_fwd
        assert [b.forward for b in mf.transformer_blocks] == orig_f_dual
        assert [b.forward for b in mf.single_transformer_blocks] == orig_f_single
        assert [b.attn.processor for b in mf.transformer_blocks] == orig_f_dprocs
        assert [b.attn.processor for b in mf.single_transformer_blocks] == orig_f_sprocs
        assert len(mf._forward_pre_hooks) == 0

        cfg_fa = RefAdaptConfig(theta=5.0, warmup_steps=1, max_cache_age=6)
        with install_flux2_refadapt(mf, cfg=cfg_fa, num_steps=4, n_noisy=4, ref_sizes=(4, 4)) as st_fa:
            for tv in t_steps:
                out_f = mf(
                    hidden_states=hs_f,
                    encoder_hidden_states=enc_f,
                    timestep=torch.tensor([tv]),
                    img_ids=img_ids_f,
                    txt_ids=txt_ids_f,
                    return_dict=False,
                )[0]
                assert torch.isfinite(out_f).all()
        mac_nat_f, mac_meth_f = estimate_flux2_macs(
            mf,
            n_txt=5,
            n_out=4,
            ref_tokens=[4, 4],
            step_active_refs=[(0, 1) for _ in range(4)],
            step_kv_refs=[(0, 1) for _ in range(4)],
            reused_by_step_layer=st_fa.reused_by_step_layer,
        )
        assert st_fa.reused_layer_frac > 0.0
        assert mac_nat_f / mac_meth_f > 1.0
        assert st_fa.mechanism_valid is True
        assert len(st_fa.per_step_cutoffs) == 4
        assert st_fa.per_step_cutoffs[0] == 0 and any(c > 0 for c in st_fa.per_step_cutoffs[1:])


def test_refadapt_within_cross_hybrid_cfg_isolation_and_cpu_offload() -> None:
    mq = _make_tiny_qwen(head_dim=32)
    hs_q = torch.randn((1, 12, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]

    # Build synthetic PreRopeInt8KV bank for steps 1..3 (calls 2..7 with cfg_branches=2)
    cross_bank: dict[tuple[int, int, int], Any] = {}
    for call_id in range(2, 8):
        for l_idx in range(3):
            for rk in range(2):
                k_t = torch.randn((1, 4, 2, 32), dtype=torch.float32)
                v_t = torch.randn((1, 4, 2, 32), dtype=torch.float32)
                cross_bank[(call_id, l_idx, rk)] = encode_pre_rope_grouped_int8(
                    k_t, v_t, layout="qwen", group_size=32
                )

    cfg_hybrid = RefAdaptConfig(
        theta=5.0,
        warmup_steps=1,
        max_cache_age=10,
        enable_cross_hybrid=True,
        cross_switch_age=1,
        store_on_cpu=True,
    )
    with torch.no_grad():
        with install_qwen_refadapt(
            mq,
            cfg=cfg_hybrid,
            num_steps=4,
            cfg_branches=2,
            cross_ref_bank=cross_bank,
            capture_cross_bank=True,
        ) as st_h:
            for s, tv in enumerate([1.0, 0.90, 0.80, 0.70]):
                for br in range(2):
                    inp = hs_q if br == 0 else hs_q * 0.5
                    out = mq(
                        hidden_states=inp,
                        encoder_hidden_states=enc_q,
                        encoder_hidden_states_mask=enc_mask_q,
                        timestep=torch.tensor([tv]),
                        img_shapes=img_shapes_q,
                        return_dict=False,
                    )[0]
                    assert torch.isfinite(out).all()

    assert st_h.mechanism_valid is True
    assert st_h.cross_age_violations == 0
    assert st_h.cross_reused_layer_frac > 0.0
    # Step 1 (age=1 <= cross_switch_age=1) stays within; steps 2..3 (age > 1) read cross
    assert 0 in st_h.within_origins_read
    assert st_h.cross_origins_read == {2, 3}
    assert set(st_h.per_branch_cutoffs.keys()) == {0, 1}
    assert len(st_h.per_branch_cutoffs[0]) == 4 and len(st_h.per_branch_cutoffs[1]) == 4
    # store_on_cpu=True kept captured cross bank entries on CPU
    assert len(st_h.captured_cross_bank.entries) > 0
    for entry in st_h.captured_cross_bank.entries.values():
        assert entry[0].device.type == "cpu" and entry[1].device.type == "cpu"

    # Also check FLUX.2 tuple cross KV bank injection
    mf = _make_tiny_flux2()
    hs_f = torch.randn((1, 12, 16))
    enc_f = torch.randn((1, 5, 32))
    img_ids_f = _make_flux2_img_ids(n_noisy=4, ref_lens=(4, 4))
    txt_ids_f = torch.zeros((1, 5, 4), dtype=torch.long)
    flux_cross: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for call_id in range(1, 4):
        for l_idx in range(4):
            for rk in range(2):
                flux_cross[(call_id, l_idx, rk)] = (torch.randn((1, 4, 2, 16)), torch.randn((1, 4, 2, 16)))
    cfg_fh = RefAdaptConfig(
        theta=5.0,
        warmup_steps=1,
        max_cache_age=10,
        enable_cross_hybrid=True,
        cross_switch_age=1,
        store_on_cpu=True,
    )
    with torch.no_grad():
        with install_flux2_refadapt(
            mf, cfg=cfg_fh, num_steps=4, cross_ref_bank=flux_cross, n_noisy=4, ref_sizes=(4, 4)
        ) as st_fh:
            for tv in [1.0, 0.90, 0.80, 0.70]:
                _ = mf(hs_f, enc_f, timestep=torch.tensor([tv]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
    assert st_fh.mechanism_valid is True
    assert st_fh.cross_age_violations == 0
    assert st_fh.cross_reused_layer_frac > 0.0
    assert st_fh.cross_origins_read == {2, 3}


# ---------------------------------------------------------------------------
# 3. ToPi + Uniform-Downsample Tests (Tiny Qwen + Tiny FLUX.2)
# ---------------------------------------------------------------------------


def test_topi_chunked_stats_sensitivity_and_budget_parity() -> None:
    torch.manual_seed(1)
    q_tgt = torch.randn((1, 10, 2, 16))
    k_non_ref = torch.randn((1, 6, 2, 16))
    k_ref = torch.randn((1, 20, 2, 16))
    v_ref = torch.randn((1, 20, 2, 16))
    key_mask = torch.tensor([[True, True, True, True, False, False]], dtype=torch.bool)

    mass_full, score_full = compute_chunked_attn_ref_stats(
        q_tgt, k_ref, v_ref, k_non_ref=k_non_ref, key_mask=key_mask, q_chunk=10
    )
    mass_chunk, score_chunk = compute_chunked_attn_ref_stats(
        q_tgt, k_ref, v_ref, k_non_ref=k_non_ref, key_mask=key_mask, q_chunk=2
    )
    assert torch.allclose(mass_chunk, mass_full, atol=1e-5, rtol=1e-5)
    assert torch.allclose(score_chunk, score_full, atol=1e-5, rtol=1e-5)

    # Exact budget parity between ToPi and Uniform-Downsample
    ref_grids = [(4, 4), (4, 6)]
    ref_sizes = [h * w for h, w in ref_grids]
    scores = torch.linspace(0.0, 1.0, steps=sum(ref_sizes))
    for keep_ratio in (0.25, 0.5, 0.75, 1.0):
        idx_topi = select_topi_keep_indices(scores, keep_ratio, ref_sizes)
        idx_unif = select_uniform_downsample_indices(ref_grids, keep_ratio)
        assert idx_topi.numel() == idx_unif.numel()
        assert torch.equal(idx_topi, torch.sort(idx_topi).values)
        assert torch.equal(idx_unif, torch.sort(idx_unif).values)
        assert len(torch.unique(idx_topi)) == idx_topi.numel()
        assert len(torch.unique(idx_unif)) == idx_unif.numel()
        assert int(idx_topi.min()) >= 0 and int(idx_topi.max()) < sum(ref_sizes)
        assert int(idx_unif.min()) >= 0 and int(idx_unif.max()) < sum(ref_sizes)

    # Sensitivity curves on tiny Qwen and tiny FLUX.2
    mq = _make_tiny_qwen()
    hs_q = torch.randn((1, 12, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]
    q_sens = measure_qwen_layer_sensitivities(
        mq,
        hidden_states=hs_q,
        encoder_hidden_states=enc_q,
        encoder_hidden_states_mask=enc_mask_q,
        timestep=torch.tensor([1.0]),
        img_shapes=img_shapes_q,
        n_noisy=4,
        num_anchor_layers=2,
        q_chunk=2,
    )
    assert q_sens["num_layers"] == 3
    assert len(q_sens["layer_sensitivity"]) == 3
    assert all(np.isfinite(v) for v in q_sens["layer_sensitivity"])
    assert len(q_sens["anchor_layers"]) == 2

    mf = _make_tiny_flux2()
    hs_f = torch.randn((1, 12, 16))
    enc_f = torch.randn((1, 5, 32))
    img_ids_f = _make_flux2_img_ids(n_noisy=4, ref_lens=(4, 4))
    txt_ids_f = torch.zeros((1, 5, 4), dtype=torch.long)
    f_sens = measure_flux2_layer_sensitivities(
        mf,
        hidden_states=hs_f,
        encoder_hidden_states=enc_f,
        timestep=torch.tensor([1.0]),
        img_ids=img_ids_f,
        txt_ids=txt_ids_f,
        n_noisy=4,
        num_anchor_layers=2,
        q_chunk=2,
    )
    assert f_sens["num_layers"] == 4
    assert len(f_sens["layer_sensitivity"]) == 4
    assert all(np.isfinite(v) for v in f_sens["layer_sensitivity"])
    assert len(f_sens["anchor_layers"]) == 2


def test_topi_physical_slicing_qwen_and_flux2() -> None:
    # Qwen physical slicing
    mq = _make_tiny_qwen()
    orig_pe_fwd = mq.pos_embed.forward
    orig_blk_fwds = [b.forward for b in mq.transformer_blocks]

    noisy_lat = torch.randn((1, 4, 16))
    ref_lat = torch.randn((1, 8, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]
    t_q = torch.tensor([1.0])

    with torch.no_grad():
        ref_out = mq(
            hidden_states=torch.cat([noisy_lat, ref_lat], dim=1),
            encoder_hidden_states=enc_q,
            encoder_hidden_states_mask=enc_mask_q,
            timestep=t_q,
            img_shapes=img_shapes_q,
            return_dict=False,
        )[0][:, :4]

        full_keep = torch.arange(8, dtype=torch.long)
        full_out = run_qwen_topi_step_wrapper(
            mq,
            noisy_latents=noisy_lat,
            image_latents=ref_lat,
            keep_indices=full_keep,
            full_img_shapes=img_shapes_q,
            encoder_hidden_states=enc_q,
            encoder_hidden_states_mask=enc_mask_q,
            timestep=t_q,
        )
        assert torch.allclose(full_out, ref_out, atol=1e-5, rtol=1e-5)

        # 50% slicing with aligned RoPE & modulate_index verified inside block execution
        seen: dict[str, Any] = {}
        blk0 = mq.transformer_blocks[0]
        orig_modulate = blk0._modulate

        def _blk0_spy(_mod: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            seen["hs_len"] = int(kwargs["hidden_states"].shape[1])
            seen["rope_len"] = int(kwargs["image_rotary_emb"][0].shape[0])

        def _modulate_spy(x: torch.Tensor, mod_params: torch.Tensor, index: torch.Tensor | None = None):
            if "mod_len" not in seen:
                seen["mod_len"] = int(index.shape[1]) if index is not None else None
            return orig_modulate(x, mod_params, index)

        keep_half = torch.tensor([0, 2, 5, 7], dtype=torch.long)
        spy_h = blk0.register_forward_pre_hook(_blk0_spy, with_kwargs=True)
        blk0._modulate = _modulate_spy  # type: ignore[method-assign]
        try:
            with install_qwen_topi_slice_hook(mq, n_noisy=4, keep_indices=keep_half, full_img_shapes=img_shapes_q):
                sliced_in = torch.cat([noisy_lat, ref_lat[:, keep_half, :]], dim=1)
                out_half = mq(
                    hidden_states=sliced_in,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=t_q,
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0][:, :4]
        finally:
            blk0._modulate = orig_modulate  # type: ignore[method-assign]
            spy_h.remove()

        assert out_half.shape == ref_out.shape
        assert torch.isfinite(out_half).all()
        assert seen["hs_len"] == 8
        assert seen["rope_len"] == 8
        assert seen["mod_len"] == 8
        assert mq.pos_embed.forward == orig_pe_fwd
        assert [b.forward for b in mq.transformer_blocks] == orig_blk_fwds

    # FLUX.2 physical slicing + probe
    mf = _make_tiny_flux2()
    orig_f_dprocs = [b.attn.processor for b in mf.transformer_blocks]
    orig_f_sprocs = [b.attn.processor for b in mf.single_transformer_blocks]

    hs_f = torch.randn((1, 12, 16))
    enc_f = torch.randn((1, 5, 32))
    img_ids_f = _make_flux2_img_ids(n_noisy=4, ref_lens=(4, 4))
    txt_ids_f = torch.zeros((1, 5, 4), dtype=torch.long)

    with torch.no_grad():
        with install_flux2_topi_probe(
            mf,
            n_txt=5,
            n_noisy=4,
            n_ref=8,
            target_layers=(0, 3),
            compute_token_scores=True,
            q_chunk=2,
            active=True,
        ) as probe:
            _ = mf(hs_f, enc_f, timestep=torch.tensor([1.0]), img_ids=img_ids_f, txt_ids=txt_ids_f, return_dict=False)[0]
        assert [b.attn.processor for b in mf.transformer_blocks] == orig_f_dprocs
        assert [b.attn.processor for b in mf.single_transformer_blocks] == orig_f_sprocs
        tok_scores = probe["token_scores"]
        assert tok_scores is not None and tok_scores.shape == (8,)

        keep_f = select_topi_keep_indices(tok_scores, 0.5, [4, 4])
        img_keep_f = torch.cat([torch.arange(4, dtype=torch.long), 4 + keep_f], dim=0)
        sliced_hs_f = hs_f[:, img_keep_f, :]
        sliced_ids_f = img_ids_f[:, img_keep_f, :]
        out_f_sliced = mf(
            hidden_states=sliced_hs_f,
            encoder_hidden_states=enc_f,
            timestep=torch.tensor([0.5]),
            img_ids=sliced_ids_f,
            txt_ids=txt_ids_f,
            return_dict=False,
        )[0][:, :4]
        assert out_f_sliced.shape == (1, 4, 16)
        assert torch.isfinite(out_f_sliced).all()

        mac_full, _ = estimate_flux2_macs(
            mf, n_txt=5, n_out=4, ref_tokens=[8], step_active_refs=[(0,)], step_kv_refs=[(0,)]
        )
        mac_pruned, _ = estimate_flux2_macs(
            mf, n_txt=5, n_out=4, ref_tokens=[int(keep_f.numel())], step_active_refs=[(0,)], step_kv_refs=[(0,)]
        )
        assert mac_full / mac_pruned > 1.0


# ---------------------------------------------------------------------------
# 4. CacheEdit Tests (Tiny Qwen zero_cond_t=True)
# ---------------------------------------------------------------------------


def test_cacheedit_earr_mask_cache_and_ghosting(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    h_prev = torch.randn((1, 36, 16))
    # Identical -> 1-token safety floor
    ed_id, st_id, stats_id = compute_earr_edit_mask(h_prev.clone(), h_prev, (6, 6), tau=0.97)
    assert ed_id.numel() == 1 and st_id.numel() == 35
    assert stats_id["bbox_xyxy"] is not None

    # Localized perturbation at (row=2, col=2) -> dilation + bbox covers 3x3 patch [1..3, 1..3]
    h_loc = h_prev.clone()
    h_loc[0, 2 * 6 + 2] = -h_loc[0, 2 * 6 + 2]
    ed_loc, st_loc, _ = compute_earr_edit_mask(
        h_loc, h_prev, (6, 6), tau=0.97, dilation_iters=1, use_bbox_alignment=True
    )
    expected_3x3 = {r * 6 + c for r in range(1, 4) for c in range(1, 4)}
    assert expected_3x3.issubset(set(ed_loc.tolist()))
    assert ed_loc.numel() + st_loc.numel() == 36

    # Global perturbation -> ratio >= full_fallback_ratio
    h_glob = -h_prev
    ed_glob, _, stats_glob = compute_earr_edit_mask(h_glob, h_prev, (6, 6), tau=0.97)
    assert ed_glob.numel() == 36
    assert stats_glob["final_editable_ratio"] >= 0.95

    # CacheEditRoundCache: total_bytes, pinned-OOM fallback, clear
    rc = CacheEditRoundCache(storage="cpu_pinned")
    rc.put_step0_final_act(torch.randn((1, 16, 16)))
    rc.put_layer_output(2, 0, torch.randn((1, 16, 16)))
    assert rc.total_bytes() > 0

    orig_empty = torch.empty

    def _oom_on_pinned_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("pin_memory"):
            raise RuntimeError("CUDA out of memory while pinning host memory")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", _oom_on_pinned_empty)
    rc_oom = CacheEditRoundCache(storage="cpu_pinned")
    rc_oom.put_step0_final_act(torch.randn((1, 8, 16)))
    assert rc_oom.pin_memory_enabled is False
    assert rc_oom.is_pinned_all is False
    assert rc_oom.total_bytes() > 0
    rc.clear()
    assert rc.total_bytes() == 0 and len(rc.acache) == 0 and rc.step0_final_act is None

    # compute_ghosting_boundary_l1
    arr = np.full((64, 64, 3), 120, dtype=np.uint8)
    im_ref = Image.fromarray(arr)
    im_same = Image.fromarray(arr.copy())
    im_diff = Image.fromarray(arr.copy())
    arr_diff = np.asarray(im_diff).copy()
    arr_diff[12:52, 12:52] = 200
    im_diff = Image.fromarray(arr_diff)
    ed_center = torch.tensor([r * 4 + c for r in (1, 2) for c in (1, 2)], dtype=torch.long)
    assert compute_ghosting_boundary_l1(im_same, im_ref, ed_center, (4, 4), band_px=16) == 0.0
    l1_diff = compute_ghosting_boundary_l1(im_diff, im_ref, ed_center, (4, 4), band_px=16)
    assert l1_diff is not None and l1_diff > 0.0


def test_cacheedit_end_to_end_capture_reuse_fallback_and_restore() -> None:
    mq = _make_tiny_qwen(dtype=torch.bfloat16)
    orig_blk_fwds = [b.forward for b in mq.transformer_blocks]

    # Target grid 4x4 (16 tokens) + 1 ref 2x2 (4 tokens) = 20 img tokens
    hs_r1 = torch.randn((1, 20, 16), dtype=torch.bfloat16)
    enc_q = torch.randn((1, 5, 32), dtype=torch.bfloat16)
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 4, 4), (1, 2, 2)]]
    cfg_ce = CacheEditConfig(tau=0.97, dilation_iters=1, use_bbox_alignment=True, full_fallback_ratio=0.95)
    cache = CacheEditRoundCache(storage="cpu_pinned")

    with torch.no_grad():
        dense_r1_s1 = mq(
            hidden_states=hs_r1,
            encoder_hidden_states=enc_q,
            encoder_hidden_states_mask=enc_mask_q,
            timestep=torch.tensor([0.5], dtype=torch.bfloat16),
            img_shapes=img_shapes_q,
            return_dict=False,
        )[0]

        with install_qwen_cacheedit(
            mq, mode="capture", cache=cache, cfg=cfg_ce, num_steps=2, cfg_branches=1, n_noisy=16, target_grid_hw=(4, 4)
        ) as st_cap:
            for tv in (1.0, 0.5):
                _ = mq(
                    hidden_states=hs_r1,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv], dtype=torch.bfloat16),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
        cap_sum = st_cap.summary(cache)
        assert cap_sum["mechanism_valid"] is True

        # Reuse on matching inputs -> 1-token safety floor -> sparse step 1 matches dense within atol=1e-4
        with install_qwen_cacheedit(
            mq, mode="reuse", cache=cache, cfg=cfg_ce, num_steps=2, cfg_branches=1, n_noisy=16, target_grid_hw=(4, 4)
        ) as st_reuse:
            out_s0 = mq(
                hidden_states=hs_r1,
                encoder_hidden_states=enc_q,
                encoder_hidden_states_mask=enc_mask_q,
                timestep=torch.tensor([1.0], dtype=torch.bfloat16),
                img_shapes=img_shapes_q,
                return_dict=False,
            )[0]
            out_s1 = mq(
                hidden_states=hs_r1,
                encoder_hidden_states=enc_q,
                encoder_hidden_states_mask=enc_mask_q,
                timestep=torch.tensor([0.5], dtype=torch.bfloat16),
                img_shapes=img_shapes_q,
                return_dict=False,
            )[0]
        assert torch.isfinite(out_s0).all()
        assert torch.allclose(out_s1.float(), dense_r1_s1.float(), atol=1e-4, rtol=1e-4)
        reuse_sum = st_reuse.summary(cache)
        assert reuse_sum["static_replay_ratio"] > 0.0
        assert reuse_sum["theoretical_macs_speedup"] > 1.0
        assert reuse_sum["mechanism_valid"] is True
        assert reuse_sum["fallback_to_dense"] is False

        # Global perturbation on step 0 -> fallback_to_dense=True
        hs_glob = hs_r1.clone()
        hs_glob[:, :16] = -hs_glob[:, :16]
        with install_qwen_cacheedit(
            mq, mode="reuse", cache=cache, cfg=cfg_ce, num_steps=2, cfg_branches=1, n_noisy=16, target_grid_hw=(4, 4)
        ) as st_fb:
            for tv in (1.0, 0.5):
                _ = mq(
                    hidden_states=hs_glob,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv], dtype=torch.bfloat16),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
        fb_sum = st_fb.summary(cache)
        assert fb_sum["fallback_to_dense"] is True
        assert fb_sum["mechanism_valid"] is True

    assert [b.forward for b in mq.transformer_blocks] == orig_blk_fwds
    assert len(mq._forward_pre_hooks) == 0


# ---------------------------------------------------------------------------
# 5. Qwen-Image-2.1 Tests (CPU Mock Causal Pipeline)
# ---------------------------------------------------------------------------


def test_qwen21_runtime_support_and_mock_kv_prefix_contracts(tmp_path: Path) -> None:
    sup = check_qwen21_runtime_support(tmp_path / "absent")
    for key in (
        "model_dir",
        "model_dir_exists",
        "has_model_index",
        "has_transformer_config",
        "diffusers_has_qwen21",
        "diffusers_version",
        "transformers_version",
        "torch_version",
        "ready",
        "reason",
    ):
        assert key in sup
    assert sup["model_dir_exists"] is False and sup["ready"] is False

    pipe = make_tiny_qwen21_mock_pipeline(num_layers=3, hidden_dim=32, num_heads=2, ref_tokens_per_img=4, noisy_tokens=4)
    rt = Qwen21Runtime(pipe, device="cpu")
    img_a = _make_solid_rgb((64, 64), (30, 60, 90))
    img_b = _make_solid_rgb((64, 64), (200, 100, 40))
    img_ap = _make_solid_rgb((64, 64), (15, 220, 80))
    img_bp = _make_solid_rgb((64, 64), (90, 20, 210))

    # NativeKV matches NoKV within atol=1e-5
    lat_nokv, _, _ = rt.generate_no_kv(prompt="combine subjects", images=[img_a, img_b], seed=0, steps=4, output_type="latent")
    lat_nat, _, _ = rt.generate_native_kv(prompt="combine subjects", images=[img_a, img_b], seed=0, steps=4, output_type="latent")
    assert torch.allclose(lat_nat, lat_nokv, atol=1e-5, rtol=1e-5)

    # Prompt-change pair: 100% ref prefix reuse, parity vs NativeKV, strictly fewer computed Q tokens than NoKV
    pair = run_qwen21_prompt_change_pair(
        rt,
        images=[img_a, img_b],
        prompt_r1="place both objects on a table",
        prompt_r2="shift lighting to warm sunset",
        seed=0,
        steps=4,
    )
    assert pair["reusable_prefix_ratio"] == 1.0
    assert pair["max_abs_diff_cross_vs_native"] <= 1e-5
    assert (
        pair["cross_stats"]["transformer_compute_stats"]["q_tokens_computed_total"]
        < pair["nokv_stats"]["transformer_compute_stats"]["q_tokens_computed_total"]
    )

    # Swap-prefix probe: tail swap [A,B]->[A,B'] == 0.5, head swap [A,B]->[A',B] == 0.0
    swap = run_qwen21_swap_prefix_probe(
        rt,
        refs_base=[img_a, img_b],
        refs_tail_swap=[img_a, img_bp],
        refs_head_swap=[img_ap, img_b],
        prompt="keep subjects coherent",
        seed=0,
        steps=4,
    )
    assert swap["tail_swap_prefix_hit_ratio"] == 0.5
    assert swap["head_swap_prefix_hit_ratio"] == 0.0
    assert swap["prefix_ordering_verified"] is True
    assert swap["tail_swap"]["max_abs_diff_cross_vs_native"] <= 1e-5
    assert swap["head_swap"]["max_abs_diff_cross_vs_native"] <= 1e-5


# ---------------------------------------------------------------------------
# 6. Orchestration Dry-Run & Summarizer Bug-Fix Regression Tests
# ---------------------------------------------------------------------------


def test_orchestrator_h12_dry_run_and_summarizer_regressions(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "h20_suite.run_h20_v2",
            "--suite",
            "h12_baselines",
            "--shards",
            "H12_smoke",
            "--dry-run",
            "--check-inputs",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    plan = json.loads(proc.stdout)
    assert plan["suite"] == "h12_baselines"
    assert plan["resolution_mode"] == "native"

    # H12 summarizer contract on synthetic H12 shards
    from h20_suite.h12_multiref_baselines import summarize_h12_run_directory

    h12_dir = tmp_path / "h12_run"
    h12_shards = {
        "H12Q_refadapt_val": {
            "model": "qwen-2509",
            "resolution_mode": "native",
            "rows": [
                {
                    "eval_id": "v0_p1",
                    "case_id": "v0",
                    "round_idx": 1,
                    "category": "multi_object",
                    "k_refs": 2,
                    "arm": "RefAdapt-Within",
                    "psnr": 31.2,
                    "mse": 0.00076,
                    "lpips": 0.032,
                    "total_request_s": 14.0,
                    "native_total_request_s": 20.0,
                    "e2e_speedup": 1.428,
                    "mac_speedup": 1.38,
                    "theoretical_macs_speedup": 1.38,
                    "mechanism_valid": True,
                    "geometry": {"resolution_mode": "native", "target_hw": [672, 1024]},
                }
            ],
        },
        "H12F_topi_eval": {
            "model": "flux2-klein-4b",
            "resolution_mode": "native",
            "rows": [
                {
                    "eval_id": "c0_r1",
                    "case_id": "c0",
                    "round_idx": 1,
                    "category": "multi_object",
                    "k_refs": 2,
                    "arm": "ToPi",
                    "psnr": 29.4,
                    "mse": 0.00115,
                    "lpips": 0.038,
                    "total_request_s": 0.72,
                    "native_total_request_s": 1.0,
                    "e2e_speedup": 1.389,
                    "mac_speedup": 1.35,
                    "theoretical_macs_speedup": 1.35,
                    "mechanism_valid": True,
                    "geometry": {"resolution_mode": "native", "target_hw": [672, 1024]},
                }
            ],
        },
        "H12Q_cacheedit_val": {
            "model": "qwen-2509",
            "resolution_mode": "native",
            "rows": [
                {
                    "eval_id": "v0_p1",
                    "case_id": "v0",
                    "round_idx": 1,
                    "category": "multi_object",
                    "k_refs": 2,
                    "arm": "CacheEdit",
                    "psnr": 30.5,
                    "mse": 0.00089,
                    "lpips": 0.034,
                    "total_request_s": 15.0,
                    "native_total_request_s": 20.0,
                    "e2e_speedup": 1.333,
                    "mac_speedup": 1.31,
                    "theoretical_macs_speedup": 1.31,
                    "mechanism_valid": True,
                    "geometry": {"resolution_mode": "native", "target_hw": [672, 1024]},
                }
            ],
        },
        "H12Q21_native_kv": {
            "model": "qwen-image-2.1",
            "resolution_mode": "native",
            "rows": [
                {
                    "eval_id": "c0_r1",
                    "case_id": "c0",
                    "round_idx": 1,
                    "category": "multi_object",
                    "k_refs": 2,
                    "arm": "Qwen21-NativeKV",
                    "psnr": 999.0,
                    "mse": 0.0,
                    "lpips": 0.0,
                    "total_request_s": 12.0,
                    "native_total_request_s": 18.0,
                    "e2e_speedup": 1.50,
                    "mac_speedup": 1.45,
                    "theoretical_macs_speedup": 1.45,
                    "mechanism_valid": True,
                    "geometry": {"resolution_mode": "native", "target_hw": [672, 1024]},
                }
            ],
        },
    }
    for sid, payload in h12_shards.items():
        sdir = h12_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "result.json").write_text(
            json.dumps({"shard": sid, "status": "ok", "wall_seconds": 1.0, "finished_at": "2026-12-30T00:00:00Z", **payload}),
            encoding="utf-8",
        )
        (sdir / "SUMMARY.md").write_text(f"# {sid}\n", encoding="utf-8")

    summarize_h12_run_directory(h12_dir)
    md_p = h12_dir / "H12_BASELINES_SUMMARY.md"
    json_p = h12_dir / "H12_BASELINES_SUMMARY.json"
    assert md_p.is_file() and json_p.is_file()
    md_text = md_p.read_text(encoding="utf-8")
    assert "| " in md_text and len(md_text.splitlines()) >= 5
    h12_obj = json.loads(json_p.read_text(encoding="utf-8"))
    assert bool(h12_obj)

    # Bug-fix regressions in scripts.summarize_h20_v2
    assert _normalise_model_name("qwen-2509-lightning-8step") == "Qwen-Image-Edit-2509-Lightning-8Step"
    assert _normalise_model_name("qwen-image-2.1") == "Qwen-Image-2.1"

    v2_dir = tmp_path / "v2_regress"
    (v2_dir / "H10A_Q_a").mkdir(parents=True, exist_ok=True)
    (v2_dir / "H10A_Q_a" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H10A_Q_a",
                "status": "ok",
                "model": "qwen-2509",
                "rows": [
                    {
                        "eval_id": "v0_p1",
                        "case_id": "v0",
                        "round_idx": 1,
                        "seed": None,
                        "category": "multi_object",
                        "k_refs": 2,
                        "arm": "Aging-Base50",
                        "psnr": 29.8,
                        "mse": 0.00105,
                        "lpips": 0.036,
                        "total_request_s": 16.0,
                        "native_total_request_s": 20.0,
                        "e2e_speedup": 1.25,
                        "mac_speedup": 1.25,
                    }
                ],
                "val12": {
                    "rows": [
                        {
                            "eval_id": "v0_p1",
                            "case_id": "v0",
                            "round_idx": 1,
                            "seed": None,
                            "category": "multi_object",
                            "k_refs": 2,
                            "arm": "Aging-Base50",
                            "psnr": 29.8,
                            "mse": 0.00105,
                            "lpips": 0.036,
                            "total_request_s": 16.0,
                            "native_total_request_s": 20.0,
                            "e2e_speedup": 1.25,
                            "mac_speedup": 1.25,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (v2_dir / "H11Q_val_gate").mkdir(parents=True, exist_ok=True)
    (v2_dir / "H11Q_val_gate" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H11Q_val_gate",
                "status": "ok",
                "model": "qwen-2509",
                "rows": [
                    {
                        "eval_id": "v0_p1",
                        "case_id": "v0",
                        "round_idx": 1,
                        "seed": 1,
                        "category": "multi_object",
                        "arm": "Expanded-Safe",
                        "target_tier": "Safe",
                        "lpips": 0.030,
                        "psnr": 31.0,
                        "mse": 0.00079,
                        "e2e_speedup": 1.35,
                        "mac_speedup": 1.35,
                        "mechanism_valid": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    v2_out = summarize_v2_run_directory(v2_dir)
    exp_md = v2_out["expanded_scan_report_md"].read_text(encoding="utf-8")
    exp_row_lines = [ln for ln in exp_md.splitlines() if "Expanded-Safe" in ln]
    assert exp_row_lines, f"Missing Expanded-Safe row in:\n{exp_md}"
    cells = [c.strip() for c in exp_row_lines[0].strip("|").split("|")]
    # Column 4 is Gate Status; Column 11 is Paired dLPIPS vs Aging [95% CI]
    assert cells[4] not in ("", "—")
    assert "Aging-Base50:" in cells[11]


# ---------------------------------------------------------------------------
# 7. Targeted Auditor Regression Tests
# ---------------------------------------------------------------------------


def test_capture_r0_cross_bank_and_refadapt_cross_hybrid_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from h20_suite.h12_multiref_baselines import _capture_r0_cross_bank_for_refadapt

    imgs = [_make_solid_rgb((64, 64), (10, 20, 30)), _make_solid_rgb((64, 64), (40, 50, 60))]
    hashes = [rgb_sha256(im) for im in imgs]

    # 1a. Mock FLUX.2 runtime: uninstrumented=False + non-empty vs empty bank
    flux_calls: list[dict[str, Any]] = []
    flux_bank_mode = {"empty": False}

    def _mock_run_flux2_request(_rt: Any, **kwargs: Any) -> dict[str, Any]:
        flux_calls.append(kwargs)
        if flux_bank_mode["empty"]:
            return {"capture_bank": SimpleNamespace(entries={})}
        return {"capture_bank": SimpleNamespace(entries={(1, 0, 0): (torch.zeros(1), torch.zeros(1))})}

    monkeypatch.setattr("h20_suite.h12_multiref_baselines.run_flux2_request", _mock_run_flux2_request)
    bank_f = _capture_r0_cross_bank_for_refadapt(
        "flux2",
        SimpleNamespace(),
        imgs=imgs,
        hashes=hashes,
        prompt_r0="place objects",
        target_h=64,
        target_w=64,
        warmup_steps=1,
        resolution_mode="native",
    )
    assert bank_f is not None and len(bank_f.entries) == 1
    assert flux_calls[-1]["uninstrumented"] is False

    flux_bank_mode["empty"] = True
    with pytest.raises(RuntimeError):
        _capture_r0_cross_bank_for_refadapt(
            "flux2",
            SimpleNamespace(),
            imgs=imgs,
            hashes=hashes,
            prompt_r0="place objects",
            target_h=64,
            target_w=64,
            warmup_steps=1,
            resolution_mode="native",
        )

    # 1b. Mock Qwen runtime: uninstrumented=False + non-empty vs empty bank
    qwen_calls: list[dict[str, Any]] = []
    qwen_bank_mode = {"return_none": False}

    class _MockQwenRT:
        def generate(self, *_args: Any, **kwargs: Any) -> tuple[Image.Image, Any, dict[str, Any]]:
            qwen_calls.append(kwargs)
            bank_obj = None if qwen_bank_mode["return_none"] else SimpleNamespace(entries={(2, 0, 0): (torch.zeros(1), torch.zeros(1))})
            return imgs[0], bank_obj, {}

    bank_q = _capture_r0_cross_bank_for_refadapt(
        "qwen",
        _MockQwenRT(),
        imgs=imgs,
        hashes=hashes,
        prompt_r0="place objects",
        target_h=64,
        target_w=64,
        warmup_steps=1,
        resolution_mode="native",
    )
    assert bank_q is not None and len(bank_q.entries) == 1
    assert qwen_calls[-1]["uninstrumented"] is False

    qwen_bank_mode["return_none"] = True
    with pytest.raises(RuntimeError):
        _capture_r0_cross_bank_for_refadapt(
            "qwen",
            _MockQwenRT(),
            imgs=imgs,
            hashes=hashes,
            prompt_r0="place objects",
            target_h=64,
            target_w=64,
            warmup_steps=1,
            resolution_mode="native",
        )

    # 1c. RefAdapt mechanism_valid guards (empty bank & zero cross reads) + probe_overhead_macs > 0
    mq = _make_tiny_qwen(head_dim=32)
    hs_q = torch.randn((1, 12, 16))
    enc_q = torch.randn((1, 5, 32))
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 2, 2), (1, 2, 2), (1, 2, 2)]]
    t_steps = [1.0, 0.90, 0.80, 0.70]

    with torch.no_grad():
        cfg_empty = RefAdaptConfig(
            theta=5.0,
            warmup_steps=1,
            max_cache_age=6,
            enable_cross_hybrid=True,
            cross_switch_age=1,
        )
        with install_qwen_refadapt(
            mq, cfg=cfg_empty, num_steps=4, cfg_branches=1, cross_ref_bank={}
        ) as st_empty:
            for tv in t_steps:
                _ = mq(
                    hidden_states=hs_q,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv]),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
        assert st_empty.mechanism_valid is False
        assert st_empty.mechanism_invalid_reason == "cross_hybrid_empty_bank"
        assert st_empty.probe_overhead_macs > 0

        non_empty_bank: dict[tuple[int, int, int], Any] = {}
        for call_id in range(1, 4):
            for l_idx in range(3):
                for rk in range(2):
                    non_empty_bank[(call_id, l_idx, rk)] = encode_pre_rope_grouped_int8(
                        torch.randn((1, 4, 2, 32)),
                        torch.randn((1, 4, 2, 32)),
                        layout="qwen",
                        group_size=32,
                    )

        cfg_zero_cross = RefAdaptConfig(
            theta=5.0,
            warmup_steps=1,
            max_cache_age=10,
            enable_cross_hybrid=True,
            cross_switch_age=99,
        )
        with install_qwen_refadapt(
            mq, cfg=cfg_zero_cross, num_steps=4, cfg_branches=1, cross_ref_bank=non_empty_bank
        ) as st_zc:
            for tv in t_steps:
                _ = mq(
                    hidden_states=hs_q,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv]),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
        assert st_zc.reused_layer_count > 0
        assert st_zc.cross_reused_layer_count == 0
        assert st_zc.mechanism_valid is False
        assert st_zc.mechanism_invalid_reason == "cross_hybrid_zero_cross_reads"


def test_qwen21_differing_area_multiref_and_layer_kv_shape() -> None:
    pipe = make_tiny_qwen21_mock_pipeline(num_layers=3, hidden_dim=32, num_heads=2)
    rt = Qwen21Runtime(pipe, device="cpu")

    # Differing-area multi-ref RGBA/RGB inputs: [(160, 128), (128, 192)], tail swap [(160, 128), (192, 128)]
    img_a = Image.new("RGBA", (160, 128), (30, 60, 90, 255))
    img_b = Image.new("RGB", (128, 192), (200, 100, 40))
    img_bp = Image.new("RGB", (192, 128), (90, 20, 210))
    img_ap = Image.new("RGBA", (160, 128), (15, 220, 80, 255))

    captured_bank = Qwen21PrefixKVBank()
    _, captured_bank, _ = rt.generate_native_kv(
        prompt="combine differing area refs",
        images=[img_a, img_b],
        seed=0,
        steps=4,
        resolution_mode="native",
        capture_prefix_bank=captured_bank,
    )
    assert 0 in captured_bank.layer_kv
    k0, v0 = captured_bank.layer_kv[0]
    assert k0.ndim == 4 and v0.ndim == 4
    assert k0.shape == v0.shape
    assert k0.shape[0] == 1 and k0.shape[2] == 2 and k0.shape[3] == 16
    assert k0.shape[1] >= sum(captured_bank.ref_token_counts)

    pair = run_qwen21_prompt_change_pair(
        rt,
        images=[img_a, img_b],
        prompt_r1="place both subjects on a desk",
        prompt_r2="change backdrop to studio lighting",
        seed=0,
        steps=4,
        resolution_mode="native",
    )
    assert pair["max_abs_diff_cross_vs_native"] <= 1e-5
    assert pair["reusable_prefix_ratio"] == 1.0

    swap = run_qwen21_swap_prefix_probe(
        rt,
        refs_base=[img_a, img_b],
        refs_tail_swap=[img_a, img_bp],
        refs_head_swap=[img_ap, img_b],
        prompt="keep subjects coherent",
        seed=0,
        steps=4,
        resolution_mode="native",
    )
    assert swap["tail_swap_prefix_hit_ratio"] == 0.5
    assert swap["head_swap_prefix_hit_ratio"] == 0.0
    assert swap["tail_swap"]["max_abs_diff_cross_vs_native"] <= 1e-5
    assert swap["head_swap"]["max_abs_diff_cross_vs_native"] <= 1e-5


def test_qwen21_official_transformer_layout_and_parity() -> None:
    import diffusers
    from h20_suite.env_paths import ensure_diffusers_qwen21
    from h20_suite.qwen21_runtime import _install_qwen21_cross_prefix_hook

    official_file = REPO_ROOT / "h20_suite" / "official_qwen21" / "transformer_qwenimage21.py"
    assert official_file.is_file(), f"Vendored official file missing: {official_file}"

    ok_load, msg_load = ensure_diffusers_qwen21()
    assert ok_load is True, msg_load
    assert hasattr(diffusers, "QwenImage21Pipeline")
    assert hasattr(diffusers, "QwenImage21Transformer2DModel")

    tr_cls = getattr(diffusers, "QwenImage21Transformer2DModel")
    kv_cls = importlib.import_module(tr_cls.__module__).QwenImage21KVCache
    torch.manual_seed(7)
    tiny_tr = tr_cls(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        context_in_dim=32,
        axes_dims_rope=(4, 6, 6),
        causal_condition=True,
    ).eval()
    # Force SDPA segment processor for CPU parity verification
    attn_proc_cls = importlib.import_module(tr_cls.__module__).QwenImage21AttnProcessor
    for blk in tiny_tr.transformer_blocks:
        blk.attn.processor = attn_proc_cls()

    ok, reason, meta = _inspect_qwen21_transformer_layout(tiny_tr)
    assert ok is True, reason
    assert meta["num_layers"] == 2

    # Build differing-area multi-ref interleaved VLM sequence:
    # 2 text + ref0(2x2=4 img => 1 slot) + 1 text + ref1(2x4=8 img => 2 slots) + 2 text + target(2x2=4 img => 1 slot)
    img_shapes = [[(1, 2, 2), (1, 2, 4), (1, 2, 2)]]
    img_mask = torch.tensor([[False, False, True, False, True, True, False, False, True]], dtype=torch.bool)
    repeats = torch.where(img_mask, 4, 1)[0]
    exp_mask = torch.repeat_interleave(img_mask[0], repeats)
    image_ids, target_mask = tiny_tr.build_token_metadata(exp_mask, img_shapes[0])
    prefix_len = int((~target_mask).sum().item())
    ref_end_positions = tuple(int((image_ids == idx).nonzero(as_tuple=True)[0][-1].item()) + 1 for idx in range(2))

    ref_lat = torch.randn((1, 12, 16))
    tgt_lat = torch.randn((1, 4, 16))
    lat_in = torch.cat([ref_lat, tgt_lat], dim=1)
    enc_r1 = torch.randn((1, 8, 32))
    enc_r2 = enc_r1.clone()
    enc_r2[:, -2:, :] = torch.randn((1, 2, 32))  # change only trailing prompt suffix

    # Step 0 extract + Step 1 cached on R1 (capture cross-round bank)
    r1_cache = kv_cls(num_layers=2)
    sess_r1, restore_r1 = _install_qwen21_cross_prefix_hook(
        tiny_tr,
        prefix_bank=None,
        new_ref_hashes=("refA", "refB"),
        new_ref_token_counts=(4, 8),
        ref_end_positions=ref_end_positions,
        prefix_len=prefix_len,
        image_ids=image_ids,
        cond_cache=r1_cache,
        cpu_offload_bank=False,
    )
    with torch.no_grad():
        _ = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r1,
            timestep=torch.tensor([1.0]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r1_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )[0]
        _ = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r1,
            timestep=torch.tensor([0.5]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r1_cache,
            kv_cache_mode="cached",
            return_dict=False,
        )[0]
    r1_bank = restore_r1()
    assert sess_r1.mechanism_valid is True
    assert r1_bank.total_bytes() > 0

    # Reference R2 NativeKV
    r2_ref_cache = kv_cls(num_layers=2)
    with torch.no_grad():
        ref0 = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r2,
            timestep=torch.tensor([1.0]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r2_ref_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )[0][:, -4:]
        ref1 = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r2,
            timestep=torch.tensor([0.5]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r2_ref_cache,
            kv_cache_mode="cached",
            return_dict=False,
        )[0][:, -4:]

    # CrossRoundPrefixKV on R2 reusing R1 bank
    r2_cross_cache = kv_cls(num_layers=2)
    sess_r2, restore_r2 = _install_qwen21_cross_prefix_hook(
        tiny_tr,
        prefix_bank=r1_bank,
        new_ref_hashes=("refA", "refB"),
        new_ref_token_counts=(4, 8),
        ref_end_positions=ref_end_positions,
        prefix_len=prefix_len,
        image_ids=image_ids,
        cond_cache=r2_cross_cache,
        cpu_offload_bank=False,
    )
    with torch.no_grad():
        cross0 = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r2,
            timestep=torch.tensor([1.0]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r2_cross_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )[0][:, -4:]
        cross1 = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r2,
            timestep=torch.tensor([0.5]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r2_cross_cache,
            kv_cache_mode="cached",
            return_dict=False,
        )[0][:, -4:]
    _ = restore_r2()
    assert sess_r2.mechanism_valid is True
    assert sess_r2.vlm_prefix_exact_match is True
    assert sess_r2.reusable_prefix_ratio == 1.0
    assert torch.allclose(cross0, ref0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross1, ref1, atol=1e-5, rtol=1e-5)

    # Partial prefix ([refA, refB] -> [refA, refC]) and head swap ([refA, refB] -> [refC, refB])
    r2_part_cache = kv_cls(num_layers=2)
    sess_part, restore_part = _install_qwen21_cross_prefix_hook(
        tiny_tr,
        prefix_bank=r1_bank,
        new_ref_hashes=("refA", "refC"),
        new_ref_token_counts=(4, 8),
        ref_end_positions=ref_end_positions,
        prefix_len=prefix_len,
        image_ids=image_ids,
        cond_cache=r2_part_cache,
        cpu_offload_bank=True,
    )
    with torch.no_grad():
        part0 = tiny_tr(
            hidden_states=lat_in,
            encoder_hidden_states=enc_r1,
            timestep=torch.tensor([1.0]),
            img_shapes=img_shapes,
            img_mask=img_mask,
            kv_cache=r2_part_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )[0][:, -4:]
    part_bank = restore_part(build_bank=True)
    assert part_bank is not None
    assert sess_part.mechanism_valid is True
    assert sess_part.reusable_prefix_ratio == 0.5
    assert sess_part.vlm_prefix_exact_match is True
    assert all(k.device.type == "cpu" and v.device.type == "cpu" for k, v in part_bank.layer_kv.values())
    assert part_bank.prefix_joint_hs is not None and part_bank.prefix_joint_hs.device.type == "cpu"

    # Verify build_bank=False returns None without crashing on both valid and unsupported layouts
    r2_abort_cache = kv_cls(num_layers=2)
    _, restore_abort = _install_qwen21_cross_prefix_hook(
        tiny_tr,
        prefix_bank=r1_bank,
        new_ref_hashes=("refC", "refB"),
        new_ref_token_counts=(4, 8),
        ref_end_positions=ref_end_positions,
        prefix_len=prefix_len,
        image_ids=image_ids,
        cond_cache=r2_abort_cache,
        cpu_offload_bank=True,
    )
    assert restore_abort(build_bank=False) is None
    assert torch.isfinite(part0).all()

    sess_bad, restore_bad = _install_qwen21_cross_prefix_hook(
        SimpleNamespace(transformer_blocks=[]),
        prefix_bank=None,
        new_ref_hashes=("refA",),
        new_ref_token_counts=(4,),
        ref_end_positions=(4,),
        prefix_len=4,
        image_ids=torch.zeros(8, dtype=torch.long),
        cond_cache=None,
        cpu_offload_bank=False,
    )
    assert sess_bad.hook_mode == "unsupported_layout"
    assert restore_bad(build_bank=False) is None
    bad_bank = restore_bad(build_bank=True)
    assert bad_bank is not None and bad_bank.prefix_metadata["hook_mode"] == "unsupported_layout"

    # Provenance check: ensure_diffusers_qwen21() keeps reporting fallback provenance after registration
    from h20_suite.env_paths import has_diffusers_qwen21

    ok_after, msg_after = has_diffusers_qwen21()
    assert ok_after is True and "fallback" in msg_after, msg_after


def test_flux2_multiple_of_16_alignment_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    tiny_flux = _make_tiny_flux2()

    class _MockFlux2ImgProc:
        def check_image_input(self, _img: Image.Image) -> None:
            return None

        def preprocess(self, img: Image.Image, height: int, width: int, resize_mode: str = "crop") -> torch.Tensor:
            del resize_mode
            assert img.size == (width, height)
            return torch.zeros((1, 3, height, width), dtype=torch.float32)

        def postprocess(self, decoded: torch.Tensor, output_type: str = "pil") -> list[Image.Image]:
            del output_type
            _, _, h, w = decoded.shape
            return [Image.new("RGB", (w, h), (128, 128, 128))]

    class _MockFlux2Pipe:
        def __init__(self, transformer: Flux2Transformer2DModel) -> None:
            self._execution_device = torch.device("cpu")
            self.vae_scale_factor = 8
            self.transformer = transformer
            self.image_processor = _MockFlux2ImgProc()
            self.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
            self.vae = SimpleNamespace(
                dtype=torch.float32,
                config=SimpleNamespace(batch_norm_eps=1e-5),
                bn=SimpleNamespace(
                    running_mean=torch.zeros(16, dtype=torch.float32),
                    running_var=torch.ones(16, dtype=torch.float32),
                ),
                decode=lambda unpacked, return_dict=False: (
                    torch.zeros((1, 3, unpacked.shape[2] * 16, unpacked.shape[3] * 16), dtype=torch.float32),
                ),
            )

        def _encode_vae_image(self, image: torch.Tensor, generator: Any = None) -> torch.Tensor:
            del generator
            _, _, h, w = image.shape
            return torch.zeros((1, 16, h // 16, w // 16), dtype=torch.float32)

        def _pack_latents(self, lat_4d: torch.Tensor) -> torch.Tensor:
            b, c, hl, wl = lat_4d.shape
            return lat_4d.permute(0, 2, 3, 1).reshape(b, hl * wl, c)

        def _unpack_latents_with_ids(self, latents: torch.Tensor, latent_ids: torch.Tensor) -> torch.Tensor:
            del latent_ids
            hl = int(math.isqrt(latents.shape[1]))
            return torch.zeros((latents.shape[0], 16, hl, hl), dtype=latents.dtype)

        def _unpatchify_latents(self, unpacked: torch.Tensor) -> torch.Tensor:
            return unpacked

        def encode_prompt(self, **_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.zeros((1, 5, 32), dtype=torch.float32), torch.zeros((1, 5, 4), dtype=torch.long)

        def prepare_latents(
            self,
            *,
            batch_size: int,
            num_latents_channels: int,
            height: int,
            width: int,
            dtype: torch.dtype,
            device: torch.device,
            generator: Any = None,
            latents: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del num_latents_channels, generator, latents
            hl, wl = height // 16, width // 16
            lat = torch.zeros((batch_size, hl * wl, 16), dtype=dtype, device=device)
            ids = torch.cartesian_prod(torch.tensor([0]), torch.arange(hl), torch.arange(wl), torch.arange(1))
            return lat, ids.unsqueeze(0).to(device)

    pipe = _MockFlux2Pipe(tiny_flux)
    img0 = _make_solid_rgb((82, 82), (40, 80, 120))
    img1 = _make_solid_rgb((98, 66), (160, 100, 60))
    orig_hashes = [rgb_sha256(img0), rgb_sha256(img1)]

    captured_req: dict[str, Any] = {}

    def _spy_run_flux2_request(_pipe: Any, **kwargs: Any) -> dict[str, Any]:
        captured_req.update(kwargs)
        ref_toks = [(im.size[0] // 16) * (im.size[1] // 16) for im in kwargs["images"]]
        out_toks = (kwargs["width"] // 16) * (kwargs["height"] // 16)
        out_im = _make_solid_rgb((kwargs["width"], kwargs["height"]), (100, 100, 100))
        return {
            "image": out_im,
            "rgb_sha256": rgb_sha256(out_im),
            "tokens": {"n_txt_tokens": 5, "n_out_tokens": out_toks, "per_ref_tokens": ref_toks},
            "geometry": {
                "target_hw": [kwargs["height"], kwargs["width"]],
                "ref_hw": [[im.size[1], im.size[0]] for im in kwargs["images"]],
            },
        }

    with monkeypatch.context() as mp:
        mp.setattr("h20_suite.flux2_runtime.run_flux2_request", _spy_run_flux2_request)
        res_ra = run_flux2_refadapt(
            pipe,
            images=[img0, img1],
            image_hashes=orig_hashes,
            prompt="edit refs",
            seed=0,
            cfg_spec=RefAdaptConfig(theta=0.0, warmup_steps=1, max_cache_age=2),
            num_inference_steps=2,
            resolution_mode="native",
        )

    assert captured_req["width"] == 80 and captured_req["height"] == 80
    aligned_sizes_ra = [im.size for im in captured_req["images"]]
    assert aligned_sizes_ra == [(80, 80), (96, 64)]
    assert captured_req["image_hashes"][0] != orig_hashes[0]
    assert captured_req["image_hashes"][1] != orig_hashes[1]
    assert captured_req["image_hashes"] == [rgb_sha256(im) for im in captured_req["images"]]
    assert res_ra["geometry"]["target_hw"] == [80, 80]

    with torch.no_grad():
        res_topi = run_flux2_topi(
            pipe,
            images=[img0, img1],
            image_hashes=orig_hashes,
            prompt="edit refs",
            seed=0,
            cfg_spec=ToPiConfig(keep_ratio=0.5, prune_start_step=1, num_anchor_layers=1, attn_probe_q_chunk=2),
            num_inference_steps=2,
            resolution_mode="native",
        )
    assert res_topi["geometry"]["target_hw"] == [80, 80]
    assert res_topi["geometry"]["ref_hw"] == [[80, 80], [64, 96]]
    assert res_topi["geometry"]["target_hw"] == res_ra["geometry"]["target_hw"]
    assert res_topi["geometry"]["ref_hw"] == res_ra["geometry"]["ref_hw"]


def test_cacheedit_static_transfer_cfg2_stride2_and_ram_guard() -> None:
    torch.manual_seed(0)
    # 4a. CacheEditRoundCache.get_layer_static & prefetch_layer_static on CPU
    rc = CacheEditRoundCache(storage="cpu_pinned")
    layer_t = torch.randn((1, 16, 16), dtype=torch.bfloat16)
    rc.put_layer_output(1, 0, layer_t)
    static_ids = torch.tensor([0, 3, 7, 11], dtype=torch.long)

    pref = rc.prefetch_layer_static(1, 0, static_ids, device="cpu", dtype=torch.float32)
    assert pref[0].shape == (1, len(static_ids), 16)
    assert pref[1] is None

    got_pref, h2d_pref = rc.get_layer_static(1, 0, static_ids, device="cpu", dtype=torch.float32, prefetched=pref)
    got_direct, h2d_direct = rc.get_layer_static(1, 0, static_ids, device="cpu", dtype=torch.float32)
    assert got_pref.shape == (1, len(static_ids), 16)
    assert got_direct.shape == (1, len(static_ids), 16)
    assert h2d_pref >= 0.0 and h2d_direct >= 0.0
    assert torch.equal(got_pref, got_direct)
    assert torch.allclose(got_direct, layer_t[:, static_ids].float(), atol=1e-5, rtol=1e-5)

    # 4b. cfg_branches=2 + capture_step_stride=2 across 4 steps
    mq = _make_tiny_qwen(dtype=torch.bfloat16)
    hs_r1 = torch.randn((1, 20, 16), dtype=torch.bfloat16)
    enc_q = torch.randn((1, 5, 32), dtype=torch.bfloat16)
    enc_mask_q = torch.ones((1, 5), dtype=torch.bool)
    img_shapes_q = [[(1, 4, 4), (1, 2, 2)]]
    cfg_stride2 = CacheEditConfig(
        tau=0.97,
        dilation_iters=1,
        use_bbox_alignment=True,
        full_fallback_ratio=0.95,
        capture_step_stride=2,
    )
    cache = CacheEditRoundCache(storage="cpu_pinned")

    with torch.no_grad():
        with install_qwen_cacheedit(
            mq, mode="capture", cache=cache, cfg=cfg_stride2, num_steps=4, cfg_branches=2, n_noisy=16, target_grid_hw=(4, 4)
        ) as st_cap:
            for tv in (1.0, 0.75, 0.5, 0.25):
                for _br in range(2):
                    _ = mq(
                        hidden_states=hs_r1,
                        encoder_hidden_states=enc_q,
                        encoder_hidden_states_mask=enc_mask_q,
                        timestep=torch.tensor([tv], dtype=torch.bfloat16),
                        img_shapes=img_shapes_q,
                        return_dict=False,
                    )[0]
        cap_sum = st_cap.summary(cache)
        assert cap_sum["captured_calls"] == 4
        assert cap_sum["mechanism_valid"] is True

        with install_qwen_cacheedit(
            mq, mode="reuse", cache=cache, cfg=cfg_stride2, num_steps=4, cfg_branches=2, n_noisy=16, target_grid_hw=(4, 4)
        ) as st_reuse:
            for tv in (1.0, 0.75, 0.5, 0.25):
                for _br in range(2):
                    _ = mq(
                        hidden_states=hs_r1,
                        encoder_hidden_states=enc_q,
                        encoder_hidden_states_mask=enc_mask_q,
                        timestep=torch.tensor([tv], dtype=torch.bfloat16),
                        img_shapes=img_shapes_q,
                        return_dict=False,
                    )[0]
        reuse_sum = st_reuse.summary(cache)
        assert reuse_sum["dense_calls"] == 4
        assert reuse_sum["sparse_calls"] == 4
        dense_call_macs = st_reuse._call_macs(mq, n_text=5, n_img_full=20, n_act=20, batch=1)
        sparse_call_macs = st_reuse._call_macs(
            mq, n_text=5, n_img_full=20, n_act=int(reuse_sum["n_dyn"]) + 4, batch=1
        )
        assert reuse_sum["theoretical_native_macs"] == 8 * dense_call_macs
        assert reuse_sum["theoretical_method_macs"] == 4 * dense_call_macs + 4 * sparse_call_macs

    # 4c. estimate_acache_bytes & run_qwen_cacheedit_pair max_acache_gib RAM guard
    assert estimate_acache_bytes(4, 3, 16, 32, dtype_bytes=2) == 4 * 3 * 16 * 32 * 2

    class _MockQwenCacheEditRT:
        def __init__(self, model: QwenImageTransformer2DModel) -> None:
            self.model = model
            self.cfg = 1.0
            self.steps = 4
            self.pipe = SimpleNamespace(_execution_device=torch.device("cpu"), vae_scale_factor=8)
            self._gen_idx = 0

        def generate(self, images: list[Image.Image], _prompt: str, **_kwargs: Any) -> tuple[Image.Image, None, dict[str, Any]]:
            del images
            for tv in (1.0, 0.75, 0.5, 0.25):
                _ = self.model(
                    hidden_states=hs_r1,
                    encoder_hidden_states=enc_q,
                    encoder_hidden_states_mask=enc_mask_q,
                    timestep=torch.tensor([tv], dtype=torch.bfloat16),
                    img_shapes=img_shapes_q,
                    return_dict=False,
                )[0]
            self._gen_idx += 1
            # R1 capture=10s, R2 reuse=4s, R2 dense=8s -> speedup=2.0, breakeven=ceil(10/4)=3
            req_s = {1: 10.0, 2: 4.0, 3: 8.0}[self._gen_idx]
            out_im = _make_solid_rgb((64, 64), (100, 110, 120))
            return out_im, None, {
                "timings": {"denoise_s": req_s * 0.8, "total_request_s": req_s},
                "geometry": {"target_hw": [64, 64], "vae_image_sizes": [[64, 64]]},
                "peak_vram_mib": 0.0,
            }

    mock_rt = _MockQwenCacheEditRT(mq)
    ref_im = _make_solid_rgb((64, 64), (30, 40, 50))
    pair_res = run_qwen_cacheedit_pair(
        mock_rt,
        images=[ref_im],
        prompt_r1="edit object",
        prompt_r2="edit object slightly",
        seed=0,
        cfg_spec=CacheEditConfig(capture_step_stride=1, max_acache_gib=1e-9),
        resolution_mode="native",
        steps=4,
        include_dense_r2=True,
        available_ram_gib_override=100.0,
    )
    ce_stats = pair_res["cacheedit_stats"]
    assert ce_stats["acache_ram_guard_triggered"] is True
    assert ce_stats["effective_capture_step_stride"] > 1
    assert ce_stats["r1_capture_s"] == pytest.approx(10.0)
    assert ce_stats["r2_e2e_speedup"] == pytest.approx(2.0)
    assert ce_stats["breakeven_rounds"] == 3


def test_load_multiref_bundle_omnicontext_arrow_direct_and_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img0 = Image.fromarray(np.full((96, 120, 3), 65, dtype=np.uint8))
    img1 = Image.fromarray(np.full((80, 112, 3), 185, dtype=np.uint8))
    b0 = _png_bytes(img0)
    b1 = _png_bytes(img1)

    assets_root = tmp_path / "assets"
    cal_dir = assets_root / "multiref_cal12"
    cal_dir.mkdir(parents=True, exist_ok=True)
    # Deliberately omit multiref_cal12_native/ so Arrow direct hydration is exercised
    reg = {
        "schema": "multiref_v2",
        "split": "cal12",
        "cases": [
            {
                "id": "case_0",
                "key": "k_000",
                "arrow_file": "data-00000-of-00001.arrow",
                "row_idx": 0,
                "images": [
                    {
                        "ref_idx": 0,
                        "path": "inputs/case_0_ref0.png",
                        "original_size": [120, 96],
                        "original_sha256": hashlib.sha256(b0).hexdigest(),
                        "original_rgb_sha256": rgb_sha256(img0),
                    },
                    {
                        "ref_idx": 1,
                        "path": "inputs/case_0_ref1.png",
                        "original_size": [112, 80],
                        "original_sha256": hashlib.sha256(b1).hexdigest(),
                        "original_rgb_sha256": rgb_sha256(img1),
                    },
                ],
            }
        ],
    }
    (cal_dir / "REGISTRATION.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")

    omni_dir = tmp_path / "omnicontext"
    omni_dir.mkdir(parents=True, exist_ok=True)
    (omni_dir / "data-00000-of-00001.arrow").write_bytes(b"mock-arrow-stream")

    class _Col:
        def __init__(self, values: list[Any]) -> None:
            self._values = values

        def to_pylist(self) -> list[Any]:
            return self._values

    state = {"images": [{"bytes": b0}, {"bytes": b1}]}

    class _Reader:
        def read_all(self) -> dict[str, _Col]:
            return {
                "key": _Col(["k_000"]),
                "input_images": _Col([state["images"]]),
            }

    mock_ipc = ModuleType("pyarrow.ipc")
    mock_ipc.open_stream = lambda _fh: _Reader()  # type: ignore[attr-defined]
    mock_pa = ModuleType("pyarrow")
    mock_pa.ipc = mock_ipc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyarrow", mock_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.ipc", mock_ipc)

    bundle = load_multiref_bundle(
        "multiref_cal12",
        assets_root=assets_root,
        resolution_mode="native",
        omnicontext_dir=omni_dir,
    )
    assert bundle["native_resolution_source"] == "omnicontext_arrow_direct"
    assert len(bundle["cases"]) == 1
    assert bundle["cases"][0]["native_resolution_source"] == "omnicontext_arrow_direct"
    assert [im["image"].size for im in bundle["cases"][0]["images"]] == [(120, 96), (112, 80)]
    assert [im["rgb_sha"] for im in bundle["cases"][0]["images"]] == [rgb_sha256(img0), rgb_sha256(img1)]

    # Image count mismatch raises ValueError loudly
    state["images"] = [{"bytes": b0}]
    with pytest.raises(ValueError, match="image count mismatch"):
        load_multiref_bundle(
            "multiref_cal12",
            assets_root=assets_root,
            resolution_mode="native",
            omnicontext_dir=omni_dir,
        )


def test_run_h20_v2_qwen21_python_dispatch_and_graceful_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from h20_suite import h12_multiref_baselines

    captured_cmds: dict[str, list[str]] = {}

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        sid = cmd[cmd.index("--shard") + 1]
        captured_cmds[sid] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("h20_suite.run_h20_v2.subprocess.run", _fake_run)
    args = run_h20_v2.parse_args(
        [
            "--suite",
            "h12_baselines",
            "--qwen21-python",
            "/opt/envs/qwen21/bin/python",
            "--resolution-mode",
            "native",
        ]
    )
    run_dir = tmp_path / "run"
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_h20_v2._run_stage(
        "Stage2",
        ["H12Q21_native_kv", "H12F_topi_eval"],
        run_dir=run_dir,
        logs_dir=logs_dir,
        idle_gpus=[0],
        args=args,
    )
    assert captured_cmds["H12Q21_native_kv"][0] == "/opt/envs/qwen21/bin/python"
    assert captured_cmds["H12F_topi_eval"][0] == sys.executable

    # Graceful skip: missing diffusers QwenImage21Pipeline -> skipped_missing_diffusers_qwen21
    out_a = tmp_path / "skip_diffusers"
    monkeypatch.setattr(
        h12_multiref_baselines,
        "check_qwen21_runtime_support",
        lambda _override=None: {
            "model_dir": "/fake/Qwen-Image-2.1",
            "model_dir_exists": True,
            "has_model_index": True,
            "has_transformer_config": True,
            "diffusers_has_qwen21": False,
            "ready": False,
            "reason": "diffusers lacks QwenImage21Pipeline",
        },
    )
    res_a = h12_multiref_baselines.run_shard({"shard_id": "H12Q21_native_kv", "out_dir": str(out_a), "gpu_idx": 0})
    assert res_a["status"] == "skipped_missing_diffusers_qwen21"
    assert json.loads((out_a / "result.json").read_text(encoding="utf-8"))["status"] == "skipped_missing_diffusers_qwen21"

    # Graceful skip: missing model dir -> skipped_missing_model
    out_b = tmp_path / "skip_model"
    monkeypatch.setattr(
        h12_multiref_baselines,
        "check_qwen21_runtime_support",
        lambda _override=None: {
            "model_dir": None,
            "model_dir_exists": False,
            "has_model_index": False,
            "has_transformer_config": False,
            "diffusers_has_qwen21": False,
            "ready": False,
            "reason": "model_dir not found",
        },
    )
    res_b = h12_multiref_baselines.run_shard({"shard_id": "H12Q21_native_kv", "out_dir": str(out_b), "gpu_idx": 0})
    assert res_b["status"] == "skipped_missing_model"
    assert json.loads((out_b / "result.json").read_text(encoding="utf-8"))["status"] == "skipped_missing_model"


def test_summarize_h20_v2_mixed_h11_h12_fast_guard_and_h12ql_topi_cal(tmp_path: Path) -> None:
    mix_dir = tmp_path / "mixed_h11_h12"
    (mix_dir / "H10A_Q_a").mkdir(parents=True, exist_ok=True)
    (mix_dir / "H10A_Q_a" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H10A_Q_a",
                "status": "ok",
                "model": "qwen-2509",
                "rows": [
                    {
                        "eval_id": "v0_p1",
                        "case_id": "v0",
                        "round_idx": 1,
                        "seed": None,
                        "category": "multi_object",
                        "k_refs": 2,
                        "arm": "Aging-Base50",
                        "psnr": 29.8,
                        "mse": 0.00105,
                        "lpips": 0.036,
                        "total_request_s": 16.0,
                        "native_total_request_s": 20.0,
                        "e2e_speedup": 1.25,
                        "mac_speedup": 1.25,
                    }
                ],
                "val12": {
                    "rows": [
                        {
                            "eval_id": "v0_p1",
                            "case_id": "v0",
                            "round_idx": 1,
                            "seed": None,
                            "category": "multi_object",
                            "k_refs": 2,
                            "arm": "Aging-Base50",
                            "psnr": 29.8,
                            "mse": 0.00105,
                            "lpips": 0.036,
                            "total_request_s": 16.0,
                            "native_total_request_s": 20.0,
                            "e2e_speedup": 1.25,
                            "mac_speedup": 1.25,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (mix_dir / "H11Q_val_gate").mkdir(parents=True, exist_ok=True)
    (mix_dir / "H11Q_val_gate" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H11Q_val_gate",
                "status": "ok",
                "model": "qwen-2509",
                "rows": [
                    {
                        "eval_id": "v0_p1",
                        "case_id": "v0",
                        "round_idx": 1,
                        "seed": 1,
                        "category": "multi_object",
                        "arm": "Expanded-Fast",
                        "target_tier": "Fast",
                        "lpips": 0.035,
                        "psnr": 30.2,
                        "mse": 0.00095,
                        "e2e_speedup": 1.50,
                        "mac_speedup": 1.50,
                        "mechanism_valid": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (mix_dir / "H12Q_refadapt_val").mkdir(parents=True, exist_ok=True)
    (mix_dir / "H12Q_refadapt_val" / "result.json").write_text(
        json.dumps(
            {
                "shard": "H12Q_refadapt_val",
                "status": "ok",
                "model": "qwen-2509",
                "resolution_mode": "native",
                "rows": [
                    {
                        "eval_id": "v0_p1",
                        "case_id": "v0",
                        "round_idx": 1,
                        "category": "multi_object",
                        "k_refs": 2,
                        "arm": "RefAdapt-Within",
                        "psnr": 31.2,
                        "mse": 0.00076,
                        "lpips": 0.032,
                        "total_request_s": 14.0,
                        "native_total_request_s": 20.0,
                        "e2e_speedup": 1.428,
                        "mac_speedup": 1.38,
                        "theoretical_macs_speedup": 1.38,
                        "mechanism_valid": True,
                        "geometry": {"resolution_mode": "native", "target_hw": [672, 1024]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    v2_out = summarize_v2_run_directory(mix_dir)
    assert "h12_summary_md" in v2_out and v2_out["h12_summary_md"].is_file()
    assert "h12_summary_json" in v2_out and v2_out["h12_summary_json"].is_file()

    exp_json = json.loads(v2_out["expanded_scan_summary_json"].read_text(encoding="utf-8"))
    fast_ops = [op for op in exp_json["val12_operating_points"] if op["arm"] == "Expanded-Fast"]
    assert len(fast_ops) == 1
    assert fast_ops[0]["gate_status"] == "passed_fast"
    assert fast_ops[0]["gate_status"] != "passed_safe"

    # H12QL_topi_cal registration and dependency check
    assert "H12QL_topi_cal" in run_h20_v2.V2_9_H12_STAGE1_SHARDS
    assert run_h20_v2.SHARD_DEPS["H12QL_topi_eval"] == ("H12QL_topi_cal",)
