# SPDX-License-Identifier: Apache-2.0
"""Unit tests covering P0 gates: structural guard, tail-safe calibration, C2-ViT partial hit, 3-way mixing, stride, P0-5, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite import _worker_v2, h8_p0_gates
from h20_suite.flux2_runtime import Flux2PreRopeStepBank, _sanitize_flux2_decision_against_bank
from h20_suite.fused_int8_rope import encode_pre_rope_grouped_int8
from h20_suite.h1_cal_val_selector import _select_best_selector_cfg
from h20_suite.omnigen2_runtime import (
    OMNIGEN2_GROUP_SIZE,
    PreRopeOmniGen2KVBank,
    _OmniGen2RunCtx,
    _layer_uses_pool_triton_omnigen2,
    _omnigen2_joint_block_sca,
    _sanitize_omnigen2_decision_against_bank,
    build_3way_omnigen2_schedule,
)
from h20_suite.online_selector import (
    GpuSketchBank,
    OnlineDecision,
    OnlineSelectorConfig,
    apply_structural_guard_to_decision,
    compute_bank_version,
    evaluate_structural_guard,
)
from h20_suite.qwen_runtime import (
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    QwenZeroDriftFrontendCache,
    _QwenRunCtx,
    _layer_uses_pool_triton,
    _per_ref_block_forward_sca,
    _sanitize_qwen_decision_against_bank,
    build_3way_qwen_schedule,
    build_qwen_schedule,
    install_vit_cache_hook,
    mutate_qwen_schedule_from_decision,
    remap_schedule_cross_origins_strided,
)
from h20_suite.v2_helpers import remap_kv_bank_refs, remap_sketch_bank_refs
from scripts.summarize_h20_v2 import summarize_v2_run_directory


def _dummy_int8_kv(seq: int, heads: int, dim: int, group_size: int = 32):
    k = torch.randn((1, seq, heads, dim), dtype=torch.bfloat16)
    v = torch.randn((1, seq, heads, dim), dtype=torch.bfloat16)
    return encode_pre_rope_grouped_int8(k, v, layout="qwen", group_size=group_size)


def test_legacy_selector_config_from_dict_backward_compat() -> None:
    legacy = {
        "model": "omnigen2",
        "mode": "cross",
        "probe_step": 7,
        "probe_layers": [0, 10, 20, 30],
        "tau_reuse": 0.34,
        "tau_fallback": 0.65,
    }
    cfg = OnlineSelectorConfig.from_dict(legacy)
    assert cfg.structural_guard_policy == "slot_and_drop"
    assert cfg.anchor_step_stride == 1
    d = cfg.to_dict()
    assert d["structural_guard_policy"] == "slot_and_drop"
    assert d["anchor_step_stride"] == 1


def test_structural_guard_lifecycle_events_and_zero_stale_reads() -> None:
    dec = OnlineDecision(
        per_ref_scores={0: 0.1, 1: 0.1, 2: 0.1},
        sensitive_ref=0,
        heterogeneity_ratio=1.0,
        reuse_refs=(0, 1),
        fresh_refs=(),
        fallback_mode="none",
    )

    # 1. Unchanged
    g_ok = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["hA", "hB"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hB"},
        bank_source_ref_hashes=("hA", "hB"),
        policy="slot_and_drop",
    )
    assert g_ok.lifecycle_event == "unchanged"
    assert g_ok.blocked_slots == ()
    assert g_ok.force_full_fresh is False
    d_ok = apply_structural_guard_to_decision(dec, g_ok, "cross")
    assert d_ok.reuse_refs == (0, 1)
    assert d_ok.structural_guard is not None and d_ok.structural_guard["stale_ref_reads"] == 0

    # 2. AddRef [A,B] -> [A,B,C] allows [0,1] and blocks missing slot 2
    g_add = evaluate_structural_guard(
        n_refs=3,
        current_hashes=["hA", "hB", "hC"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hB"},
        bank_source_ref_hashes=("hA", "hB"),
        policy="slot_and_drop",
    )
    assert g_add.lifecycle_event == "add_ref"
    assert g_add.blocked_slots == (2,)
    assert g_add.blocked_reasons[2] == "missing_in_bank"
    assert g_add.force_full_fresh is False
    dec_add = OnlineDecision(
        per_ref_scores={0: 0.1, 1: 0.1, 2: 0.1},
        sensitive_ref=0,
        heterogeneity_ratio=1.0,
        reuse_refs=(0, 1, 2),
        fresh_refs=(),
        fallback_mode="none",
    )
    d_add = apply_structural_guard_to_decision(dec_add, g_add, "cross")
    assert d_add.reuse_refs == (0, 1)
    assert d_add.fresh_refs == (2,)
    assert d_add.structural_guard is not None and d_add.structural_guard["stale_ref_reads"] == 0

    # 3. Swap [A,B] -> [A,B'] blocks slot 1 by hash_mismatch under slot_and_drop; forces full_fresh under strict_set
    g_sw = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["hA", "hB2"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hB"},
        bank_source_ref_hashes=("hA", "hB"),
        policy="slot_and_drop",
    )
    assert g_sw.lifecycle_event == "swap_ref"
    assert g_sw.blocked_slots == (1,)
    assert g_sw.blocked_reasons[1] == "hash_mismatch"
    d_sw = apply_structural_guard_to_decision(dec, g_sw, "cross")
    assert d_sw.reuse_refs == (0,)
    assert d_sw.fresh_refs == (1,)
    assert d_sw.structural_guard is not None and d_sw.structural_guard["stale_ref_reads"] == 0

    g_sw_strict = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["hA", "hB2"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hB"},
        bank_source_ref_hashes=("hA", "hB"),
        policy="strict_set",
    )
    assert g_sw_strict.force_full_fresh is True
    assert apply_structural_guard_to_decision(dec, g_sw_strict, "cross").fallback_mode == "full_fresh"

    # 4. DropRef [A,B,C] -> [A,C] remapped forces full_fresh under slot_and_drop
    g_dr = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["hA", "hC"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 64},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hC"},
        bank_source_ref_hashes=("hA", "hB", "hC"),
        policy="slot_and_drop",
    )
    assert g_dr.lifecycle_event == "drop_ref"
    assert g_dr.removed_source_hashes == ("hB",)
    assert g_dr.force_full_fresh is True
    d_dr = apply_structural_guard_to_decision(dec, g_dr, "cross")
    assert d_dr.reuse_refs == ()
    assert d_dr.fallback_mode == "full_fresh"
    assert d_dr.structural_guard is not None and d_dr.structural_guard["stale_ref_reads"] == 0

    # 5. Token length mismatch
    g_len = evaluate_structural_guard(
        n_refs=2,
        current_hashes=["hA", "hB"],
        bank_present_refs={0, 1},
        bank_ref_lens={0: 64, 1: 32},
        current_ref_tokens=[64, 64],
        bank_ref_sha_by_k={0: "hA", 1: "hB"},
        bank_source_ref_hashes=("hA", "hB"),
        policy="slot_and_drop",
    )
    assert g_len.blocked_reasons[1] == "token_len_mismatch"


def test_bank_identity_metadata_remap_and_to_int8_copy_all_three_models() -> None:
    ver = compute_bank_version(("hA", "hB", "hC"), (14, 15), "bf16")
    k0 = torch.randn((1, 8, 2, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 8, 2, 32), dtype=torch.bfloat16)
    ko = torch.randn((1, 8, 2, OMNIGEN2_GROUP_SIZE), dtype=torch.bfloat16)
    vo = torch.randn((1, 8, 2, OMNIGEN2_GROUP_SIZE), dtype=torch.bfloat16)

    # OmniGen2
    bo = PreRopeOmniGen2KVBank(
        payload_dtype="bf16",
        pin_memory=False,
        ref_sha_by_k={0: "hA", 1: "hB", 2: "hC"},
        source_ref_hashes=("hA", "hB", "hC"),
        bank_version=ver,
        entries={(14, 0, 0): (ko, vo), (14, 0, 1): (ko, vo), (14, 0, 2): (ko, vo)},
    )
    bo_i8 = bo.to_int8_copy(group_size=OMNIGEN2_GROUP_SIZE, pin_memory=False)
    assert bo_i8.ref_sha_by_k == bo.ref_sha_by_k
    assert bo_i8.source_ref_hashes == ("hA", "hB", "hC")
    assert bo_i8.bank_version == ver
    bo_rm = remap_kv_bank_refs(bo, {0: 0, 2: 1})
    assert bo_rm.ref_sha_by_k == {0: "hA", 1: "hC"}
    assert bo_rm.source_ref_hashes == ("hA", "hB", "hC")
    assert bo_rm.bank_version == ver

    # Verify sanitize detects drop_ref after remap
    dec = OnlineDecision({0: 0.1, 1: 0.1}, 0, 1.0, (0, 1), (), "none")
    san_o = _sanitize_omnigen2_decision_against_bank(dec, bo_rm, [8, 8], "cross", current_hashes=["hA", "hC"])
    assert san_o.fallback_mode == "full_fresh"
    assert san_o.structural_guard is not None and san_o.structural_guard["lifecycle_event"] == "drop_ref"

    # Qwen
    bq = PreRopeQwenKVBank(
        payload_dtype="bf16",
        pin_memory=False,
        ref_sha_by_k={0: "hA", 1: "hB", 2: "hC"},
        source_ref_hashes=("hA", "hB", "hC"),
        bank_version=ver,
        entries={(15, 0, 0): (k0, v0), (15, 0, 1): (k0, v0), (15, 0, 2): (k0, v0)},
    )
    bq_i8 = bq.to_int8_copy(group_size=32, pin_memory=False)
    assert bq_i8.ref_sha_by_k == bq.ref_sha_by_k
    assert bq_i8.source_ref_hashes == ("hA", "hB", "hC")
    assert bq_i8.bank_version == ver
    bq_rm = remap_kv_bank_refs(bq, {0: 0, 2: 1})
    assert bq_rm.ref_sha_by_k == {0: "hA", 1: "hC"}
    assert bq_rm.source_ref_hashes == ("hA", "hB", "hC")
    san_q = _sanitize_qwen_decision_against_bank(dec, bq_rm, [8, 8, 8], "cross", current_hashes=["hA", "hC"])
    assert san_q.fallback_mode == "full_fresh"

    # FLUX.2
    bf = Flux2PreRopeStepBank(
        payload_dtype="bf16",
        pin_memory=False,
        ref_sha_by_k={0: "hA", 1: "hB", 2: "hC"},
        ref_tokens_by_k={0: 8, 1: 8, 2: 8},
        source_ref_hashes=("hA", "hB", "hC"),
        bank_version=ver,
        entries={(2, 0, 0): (k0, v0), (2, 0, 1): (k0, v0), (2, 0, 2): (k0, v0)},
    )
    bf_i8 = bf.to_int8_copy(group_size=32, pin_memory=False)
    assert bf_i8.source_ref_hashes == ("hA", "hB", "hC")
    assert bf_i8.bank_version == ver
    bf_rm = remap_kv_bank_refs(bf, {0: 0, 2: 1})
    assert bf_rm.ref_sha_by_k == {0: "hA", 1: "hC"}
    assert bf_rm.source_ref_hashes == ("hA", "hB", "hC")
    san_f = _sanitize_flux2_decision_against_bank(dec, bf_rm, [8, 8], "cross", current_hashes=["hA", "hC"])
    assert san_f.fallback_mode == "full_fresh"

    # Sketch bank remap preserves source_ref_hashes
    sk = GpuSketchBank(
        probe_step=7,
        probe_layers=(0,),
        pool_stride=4,
        n_refs=3,
        ref_sha_by_k={0: "hA", 1: "hB", 2: "hC"},
        source_ref_hashes=("hA", "hB", "hC"),
        entries={(0, 0): k0, (0, 1): k0, (0, 2): k0},
    )
    sk_rm = remap_sketch_bank_refs(sk, {0: 0, 2: 1})
    assert sk_rm.ref_sha_by_k == {0: "hA", 1: "hC"}
    assert sk_rm.source_ref_hashes == ("hA", "hB", "hC")


def test_omnigen2_tail_safe_calibration_prevents_wholebundle_collapse() -> None:
    # Mimic Cal12 where WholeBundle mean_lpips <= 0.04 but has severe tail outliers (0.115, 0.077)
    samples: list[dict[str, Any]] = []
    wb_tails = [0.115, 0.077, 0.012, 0.010, 0.011, 0.009, 0.010, 0.011, 0.012, 0.010, 0.011, 0.009]
    scores_list = [
        {0: 0.18, 1: 0.45},
        {0: 0.19, 1: 0.42},
        *[{0: 0.15, 1: 0.20} for _ in range(10)],
    ]
    for i, (wb_lp, sc) in enumerate(zip(wb_tails, scores_list)):
        sel_lp = 0.025 if i < 2 else wb_lp
        samples.append(
            {
                "case_id": f"c{i}",
                "scores": sc,
                "outcomes": {
                    ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0},
                    ("late25", ()): {"lpips": 0.032 if i < 2 else 0.008, "mac_speedup": 1.12, "e2e_speedup": 1.10},
                    ("reuse", (0, 1)): {"lpips": wb_lp, "mac_speedup": 1.32, "e2e_speedup": 1.28},
                    ("reuse", (0,)): {"lpips": sel_lp, "mac_speedup": 1.22, "e2e_speedup": 1.18},
                    ("reuse", (1,)): {"lpips": wb_lp, "mac_speedup": 1.22, "e2e_speedup": 1.18},
                },
            }
        )
    base_cfg = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=7,
        probe_layers=(0, 10, 20, 30),
        tau_reuse=0.35,
        tau_fallback=0.65,
        qwen_fallback_mode="late25",
        reuse_start_cross=14,
        within_anchor_step=13,
    )
    _, leg_sum = _select_best_selector_cfg(samples, base_cfg, tail_safe=False)
    ts_cfg, ts_sum = _select_best_selector_cfg(samples, base_cfg, tail_safe=True)
    assert leg_sum["degenerate_to_wholebundle"] is True
    assert ts_sum["degenerate_to_wholebundle"] is False
    assert ts_sum["cal_max_lpips"] <= 0.055
    assert ts_sum["cal_mean_mac_speedup"] > 1.05
    assert ts_cfg.tau_reuse <= 0.40


@pytest.mark.parametrize("return_model_output", [False, True])
def test_partial_hit_c2_vit_cache_exact_parity(return_model_output: bool) -> None:
    torch.manual_seed(0)

    class _DummyVisual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spatial_merge_size = 1
            self.proj = nn.Linear(8, 8)

        def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor | None = None, **kwargs: Any):
            out = self.proj(hidden_states)
            if return_model_output:
                return BaseModelOutputWithPooling(last_hidden_state=out, pooler_output=out[:1])
            return out

    vis = _DummyVisual()
    fe = QwenZeroDriftFrontendCache()
    img0 = torch.randn((4, 8))
    img1 = torch.randn((4, 8))
    thw1 = torch.tensor([[1, 2, 2]])
    thw2 = torch.tensor([[1, 2, 2], [1, 2, 2]])
    both = torch.cat([img0, img1], dim=0)

    with install_vit_cache_hook(vis, fe, active_image_hashes=["sha0"], populate=True):
        _ = vis(img0, grid_thw=thw1)

    with torch.no_grad():
        ref_out = vis(both, grid_thw=thw2)
    with install_vit_cache_hook(vis, fe, active_image_hashes=["sha0", "sha1"], populate=True):
        cac_out = vis(both, grid_thw=thw2)

    assert fe.vit_hits == 1
    assert fe.vit_misses == 2
    if return_model_output:
        assert float((ref_out.last_hidden_state - cac_out.last_hidden_state).abs().max().item()) <= 1e-6
    else:
        assert float((ref_out - cac_out).abs().max().item()) <= 1e-6


def test_batch_exact_c2_vit_cache_bypasses_partial_and_batch_size_mismatch() -> None:
    torch.manual_seed(11)
    call_lens: list[int] = []

    class _BatchSensitiveVisual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spatial_merge_size = 1
            self.proj = nn.Linear(8, 8)

        def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor | None = None, **kwargs: Any):
            _ = grid_thw, kwargs
            call_lens.append(int(hidden_states.shape[0]))
            # Amplify batch-size dependence deliberately so stale/partial reuse is caught immediately.
            return self.proj(hidden_states) + 0.25 * hidden_states.mean(dim=0, keepdim=True)

    vis = _BatchSensitiveVisual()
    fe = QwenZeroDriftFrontendCache()
    img0 = torch.randn((4, 8))
    img1 = torch.randn((4, 8))
    img1_sw = torch.randn((4, 8))
    img2 = torch.randn((4, 8))
    thw1 = torch.tensor([[1, 2, 2]])
    thw2 = torch.tensor([[1, 2, 2], [1, 2, 2]])
    thw3 = torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]])
    b01 = torch.cat([img0, img1], dim=0)
    b01s = torch.cat([img0, img1_sw], dim=0)
    b012 = torch.cat([img0, img1, img2], dim=0)
    b02 = torch.cat([img0, img2], dim=0)

    with torch.no_grad():
        ref0 = vis(img0, grid_thw=thw1)
        ref01 = vis(b01, grid_thw=thw2)
        ref01s = vis(b01s, grid_thw=thw2)
        ref012 = vis(b012, grid_thw=thw3)
        ref02 = vis(b02, grid_thw=thw2)
    call_lens.clear()

    # 1. Populate [img0] -> repeat [img0] hits cleanly with 0.0 diff.
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0"], populate=True, require_batch_exact=True):
        _ = vis(img0, grid_thw=thw1)
    assert call_lens == [4]
    call_lens.clear()
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0"], populate=True, require_batch_exact=True):
        o0 = vis(img0, grid_thw=thw1)
    assert call_lens == []
    assert fe.vit_hits == 1
    assert float((o0 - ref0).abs().max().item()) == 0.0

    # 2. Chained K=1 -> K=2: batch_counts changes (4,) -> (4,4), so full unsplit forward runs (0.0 diff).
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0", "h1"], populate=True, require_batch_exact=True):
        o01 = vis(b01, grid_thw=thw2)
    assert call_lens == [8]
    assert float((o01 - ref01).abs().max().item()) == 0.0
    call_lens.clear()

    # 3. Same-batch [img0, img1] hits 100% with zero forward calls.
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0", "h1"], populate=True, require_batch_exact=True):
        o01_hit = vis(b01, grid_thw=thw2)
    assert call_lens == []
    assert fe.vit_hits == 3
    assert float((o01_hit - ref01).abs().max().item()) == 0.0

    # 4. Swap partial hit [img0, img1_sw] bypasses to full unsplit forward and increments vit_partial_bypasses.
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0", "h1s"], populate=True, require_batch_exact=True):
        o01s = vis(b01s, grid_thw=thw2)
    assert call_lens == [8]
    assert fe.vit_partial_bypasses == 1
    assert float((o01s - ref01s).abs().max().item()) == 0.0
    call_lens.clear()

    # 5. DropRef K=3 -> K=2: populate [img0, img1, img2], then [img0, img2] must NOT reuse N=12 entries.
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0", "h1", "h2"], populate=True, require_batch_exact=True):
        o012 = vis(b012, grid_thw=thw3)
    assert call_lens == [12]
    assert float((o012 - ref012).abs().max().item()) == 0.0
    call_lens.clear()
    with install_vit_cache_hook(vis, fe, active_image_hashes=["h0", "h2"], populate=True, require_batch_exact=True):
        o02 = vis(b02, grid_thw=thw2)
    assert call_lens == [8]
    assert float((o02 - ref02).abs().max().item()) == 0.0
    assert fe.stats()["vit_partial_bypasses"] >= 1


def test_mixed_3way_schedules_and_cpu_block_fallback_qwen_and_omnigen2() -> None:
    torch.manual_seed(7)
    # Qwen 3-way schedule & unfused fallback with INT8 cross + BF16 within
    q_sc = build_3way_qwen_schedule("Mix3", 3, ("cross", "within", "fresh"), start_step=3, within_anchor_step=2, steps=5, branches=2)
    assert q_sc.actions[3][0] == ("cross", "within", "fresh")
    assert q_sc.origins[3][0] == (3, 2, None)
    assert q_sc.cross_calls_needed() == (6, 7, 8, 9)

    dim, heads, hdim = 64, 2, 32
    q_cross = PreRopeQwenKVBank(
        payload_dtype="int8",
        pin_memory=False,
        entries={(6, 0, 0): _dummy_int8_kv(4, heads, hdim, group_size=32)},
    )
    q_ctx = _QwenRunCtx(
        q_sc,
        supply_mode="async_h2d_int8",
        cross_bank=q_cross,
        capture_bank=None,
        capture_calls=frozenset(),
        use_triton=False,
    )
    q_ctx.call = 6
    q_ctx.group_sizes = [4, 4, 4, 4]
    q_ctx.within_bank.entries[(4, 0, 1)] = (
        torch.randn((1, 4, heads, hdim), dtype=torch.float32),
        torch.randn((1, 4, heads, hdim), dtype=torch.float32),
    )
    assert _layer_uses_pool_triton(q_ctx, 6, 0) is False

    class _DummyQwenBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.zero_cond_t = False
            self.img_mod = nn.Linear(dim, dim * 12)
            self.txt_mod = nn.Linear(dim, dim * 12)
            self.img_norm1 = nn.Identity()
            self.txt_norm1 = nn.Identity()
            self.img_norm2 = nn.Identity()
            self.txt_norm2 = nn.Identity()
            self.img_mlp = nn.Identity()
            self.txt_mlp = nn.Identity()
            self.attn = SimpleNamespace(
                heads=heads,
                to_q=nn.Linear(dim, dim),
                to_k=nn.Linear(dim, dim),
                to_v=nn.Linear(dim, dim),
                add_q_proj=nn.Linear(dim, dim),
                add_k_proj=nn.Linear(dim, dim),
                add_v_proj=nn.Linear(dim, dim),
                to_out=[nn.Linear(dim, dim), nn.Identity()],
                to_add_out=nn.Linear(dim, dim),
                norm_q=None,
                norm_k=None,
                norm_added_q=None,
                norm_added_k=None,
                processor=SimpleNamespace(_attention_backend=None, _parallel_config=None),
            )

        @staticmethod
        def _modulate(x, mod, idx=None):
            _ = mod, idx
            return x, torch.ones((x.shape[0], dim), dtype=x.dtype)

    q_blk = _DummyQwenBlock()
    hs_q = torch.randn((1, 16, dim), dtype=torch.float32)
    tx_q = torch.randn((1, 3, dim), dtype=torch.float32)
    temb_q = torch.randn((1, dim), dtype=torch.float32)
    img_fr = torch.polar(torch.ones((16, hdim // 2)), torch.zeros((16, hdim // 2)))
    txt_fr = torch.polar(torch.ones((3, hdim // 2)), torch.zeros((3, hdim // 2)))
    tx_out, hs_out = _per_ref_block_forward_sca(q_blk, 0, hs_q, tx_q, temb_q, (img_fr, txt_fr), q_ctx)
    assert hs_out.shape == hs_q.shape
    assert tx_out.shape == tx_q.shape
    assert q_ctx.h2d_bytes > 0

    # OmniGen2 3-way schedule & unfused fallback with INT8 cross + BF16 within
    o_sc = build_3way_omnigen2_schedule("OMix3", 3, ("cross", "within", "fresh"), start_step=3, within_anchor_step=2, steps=5, branches=2)
    assert o_sc.actions[3][0] == ("cross", "within", "fresh")
    assert o_sc.origins[3][0] == (3, 2, None)
    o_hdim = OMNIGEN2_GROUP_SIZE
    o_dim = heads * o_hdim
    o_cross = PreRopeOmniGen2KVBank(
        payload_dtype="int8",
        group_size=OMNIGEN2_GROUP_SIZE,
        pin_memory=False,
        entries={(6, 0, 0): _dummy_int8_kv(4, heads, o_hdim, group_size=OMNIGEN2_GROUP_SIZE)},
    )
    o_ctx = _OmniGen2RunCtx(
        schedule=o_sc,
        supply_mode="async_h2d_int8",
        cross_bank=o_cross,
        capture_bank=None,
        capture_calls=frozenset(),
        use_triton=False,
        packed_int8=False,
        capture_sketch_bank=None,
        online_observer=None,
        resident_gpu_bank={},
        ring_buf=None,
        slot_pool=None,
        capture_stream=None,
        q_heads=heads,
        kv_heads=heads,
        head_dim=o_hdim,
    )
    o_ctx.call = 6
    o_ctx.cap_len = 3
    o_ctx.img_len = 4
    o_ctx.total_seq = 19
    o_ctx.ref_spans = [(3, 7), (7, 11), (11, 15)]
    o_ctx.active_spans = [("text", -1, 0, 3), ("ref", 2, 3, 7), ("noisy", -1, 7, 11)]
    o_ctx.full_rotary_1d = torch.polar(torch.ones((1, 19, o_hdim // 2)), torch.zeros((1, 19, o_hdim // 2)))
    o_ctx.active_rotary_1d = torch.polar(torch.ones((1, 11, o_hdim // 2)), torch.zeros((1, 11, o_hdim // 2)))
    o_ctx.within_bank.entries[(4, 0, 1)] = (
        torch.randn((1, 4, heads, o_hdim), dtype=torch.float32),
        torch.randn((1, 4, heads, o_hdim), dtype=torch.float32),
    )
    assert _layer_uses_pool_triton_omnigen2(o_ctx, 6, 0) is False

    o_blk = SimpleNamespace(
        modulation=False,
        norm1=nn.Identity(),
        norm2=nn.Identity(),
        ffn_norm1=nn.Identity(),
        ffn_norm2=nn.Identity(),
        feed_forward=nn.Identity(),
        attn=SimpleNamespace(
            to_q=nn.Linear(o_dim, o_dim),
            to_k=nn.Linear(o_dim, o_dim),
            to_v=nn.Linear(o_dim, o_dim),
            norm_q=None,
            norm_k=None,
            scale=o_hdim**-0.5,
            to_out=[nn.Linear(o_dim, o_dim), nn.Identity()],
        ),
    )
    act_o = torch.randn((1, 11, o_dim), dtype=torch.float32)
    out_o = _omnigen2_joint_block_sca(
        o_blk, 0, act_o, torch.zeros((1, o_dim)), o_ctx, lambda x, *_args, **_kw: x
    )
    assert out_o.shape == act_o.shape
    # On CPU active_hs.device matches entry.k_int8.device so no host-to-device transfer occurs.
    assert o_ctx.h2d_bytes == 0
    assert o_cross.nbytes > 0


def test_qwen_temporal_anchor_step_stride_isolation() -> None:
    base = build_qwen_schedule("Native", 2, steps=28, branches=2)
    dec = OnlineDecision({0: 0.1, 1: 0.1}, 0, 1.0, (0, 1), (), "none")
    cfg1 = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=7, probe_layers=(0,), pool_stride=4, tau_reuse=0.3, tau_fallback=0.6, reuse_start_cross=15, anchor_step_stride=1)
    cfg2 = OnlineSelectorConfig.from_dict({**cfg1.to_dict(), "anchor_step_stride": 2})
    cfg3 = OnlineSelectorConfig.from_dict({**cfg1.to_dict(), "anchor_step_stride": 3})

    s1 = mutate_qwen_schedule_from_decision(base, dec, cfg1)
    s2 = mutate_qwen_schedule_from_decision(base, dec, cfg2)
    s3 = mutate_qwen_schedule_from_decision(base, dec, cfg3)
    s2_rm = remap_schedule_cross_origins_strided(s1, start_step=15, stride=2)
    s3_rm = remap_schedule_cross_origins_strided(s1, start_step=15, stride=3)

    assert s1.actions == s2.actions == s3.actions == s2_rm.actions == s3_rm.actions
    assert s2.origins == s2_rm.origins
    assert s3.origins == s3_rm.origins
    assert len(s1.cross_calls_needed()) == 26
    assert len(s2.cross_calls_needed()) == 14
    assert len(s3.cross_calls_needed()) == 10
    assert cfg2.pool_stride == 4

    # Subset bank byte accounting reflects stored calls strictly
    kv = torch.zeros((1, 4, 2, 32), dtype=torch.bfloat16)
    bank = PreRopeQwenKVBank(
        payload_dtype="bf16",
        pin_memory=False,
        capture_calls=s1.cross_calls_needed(),
        entries={(c, 0, 0): (kv, kv) for c in s1.cross_calls_needed()},
    )
    b2 = h8_p0_gates._subset_kv_bank_calls(bank, set(s2.cross_calls_needed()))
    assert b2.nbytes * 26 == bank.nbytes * 14


def test_p0_5_prompt_contract_and_summarizer_p0_report(tmp_path: Path) -> None:
    h5_src = (REPO_ROOT / "h20_suite" / "h5_ortho_scaling_probe.py").read_text(encoding="utf-8")
    assert 'p_r1 = f"{p_r0} {str(c[\'prompts\'][\'P2_local\']).strip()}"' in h5_src
    assert '"prompt_contract": "refinement_append"' in h5_src

    run_dir = tmp_path / "run_p0"
    shards = {
        "H5Q_scale": {
            "shard": "H5Q_scale",
            "status": "ok",
            "rows": [{"resolution": 512, "k_refs": 2, "case_id": "dev_k2", "arm": "Native", "psnr": 999.0, "exact_match": True, "lpips": 0.0, "total_request_s": 10.0, "denoise_speedup": 1.0, "e2e_speedup": 1.0, "h2d_mib": 0.0}],
        },
        "H6Q_scale_all": {
            "shard": "H6Q_scale_all",
            "status": "ok",
            "prompt_contract": "refinement_append",
            "rows": [{"resolution": 512, "k_refs": 2, "case_id": "dev_k2", "arm": "Native", "prompt_contract": "refinement_append", "psnr": 999.0, "exact_match": True, "lpips": 0.0, "total_request_s": 10.0, "denoise_speedup": 1.0, "e2e_speedup": 1.0, "h2d_mib": 0.0}],
        },
        "H8O_p0_val_guard": {
            "shard": "H8O_p0_val_guard",
            "status": "ok",
            "calibration": {"online_cross": {"tau_reuse": 0.30, "tau_fallback": 0.58, "always_keep_top1_fresh_if_hetero": 1.2}},
            "val12_win_loss_tie_vs_wb": {"algo_only": {"wins": 4, "losses": 1, "ties": 19, "total": 24}, "full_system": {"wins": 4, "losses": 1, "ties": 19, "total": 24}},
            "lifecycle_guard": {"guarded_stale_ref_reads": 0, "rows": [{"policy": "slot_and_drop", "stale_ref_reads": 0}]},
            "chained_isolation": {"verdict": "int8_recursive_compounding", "c1c2_effect_lpips": 0.0002, "int8_effect_lpips": 0.0091, "max_pos_embeds_abs_diff": 0.0},
        },
        "H8O_p0_mech_oracle": {
            "shard": "H8O_p0_mech_oracle",
            "status": "ok",
            "drift_summary": {"mean_delta_c_k": 0.31, "mean_delta_t_anchor_k": 0.14, "mean_delta_t_adj1_k": 0.04},
            "oracle_summary": {"gate_verdict": "STAY_2WAY_CROSS_FRESH"},
        },
        "H8Q_p0_sparse_stride": {
            "shard": "H8Q_p0_sparse_stride",
            "status": "ok",
            "decision_exact_match_rate": 1.0,
            "stride_summary": [
                {"anchor_step_stride": 1, "n": 2, "mean_stored_steps": 13.0, "mean_bank_host_ram_mib": 100.0, "mean_bank_ram_reduction_pct": 0.0, "mean_h2d_mib": 100.0, "mean_mac_speedup": 1.15, "mean_e2e_speedup": 1.08, "mean_lpips": 0.021, "mean_delta_lpips_vs_stride1": 0.0},
                {"anchor_step_stride": 2, "n": 2, "mean_stored_steps": 7.0, "mean_bank_host_ram_mib": 53.8, "mean_bank_ram_reduction_pct": 46.2, "mean_h2d_mib": 100.0, "mean_mac_speedup": 1.15, "mean_e2e_speedup": 1.08, "mean_lpips": 0.023, "mean_delta_lpips_vs_stride1": 0.002},
            ],
        },
    }
    for sid, obj in shards.items():
        sd = run_dir / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps(obj), encoding="utf-8")

    out = summarize_v2_run_directory(run_dir)
    assert "p0_gate_report_md" in out and Path(out["p0_gate_report_md"]).is_file()
    p0_txt = Path(out["p0_gate_report_md"]).read_text(encoding="utf-8")
    assert "H8O_p0_val_guard" in p0_txt
    assert "STAY_2WAY_CROSS_FRESH" in p0_txt
    assert "H8Q_p0_sparse_stride" in p0_txt

    sum_md = Path(out["summary_md"]).read_text(encoding="utf-8")
    assert "Superseded by `H6Q_scale_all`" in sum_md
    matrix = json.loads(Path(out["main_matrix_json"]).read_text(encoding="utf-8"))
    assert matrix["scale_prompt_contracts"]["Qwen-Image-Edit-2509"] == "refinement_append"


def test_p0_worker_specs_and_launcher_dry_run() -> None:
    expected = ("H8O_p0_val_guard", "H8O_p0_mech_oracle", "H8Q_p0_mech_oracle", "H8Q_p0_sparse_stride")
    for sid in expected:
        assert sid in _worker_v2.SHARD_SPECS
    p_run = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_h20_p0_gates.sh"), "--mode", "smoke", "--dry-run"],
        cwd=str(REPO_ROOT),
        env={"PATH": "/usr/bin:/bin", "PYTHON_BIN": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(p_run.stdout)
    assert set(expected).issubset(set(plan["stage2_shards"]))


def test_waterfall_swap_pairs_tail_swap_schema_for_k2_and_k3() -> None:
    from h20_suite.common import load_waterfall_bundle

    wf = load_waterfall_bundle()
    seen_ids = set()
    for sp in wf["swap_pairs"]:
        k_refs = int(sp["k"])
        seen_ids.add(sp["swap_id"])
        keys_base = ("A", "B") if k_refs == 2 else ("A", "B", "C")
        base_nodes = [sp[k] for k in keys_base]
        sw_idx, sw_key, sw_slot_lbl = h8_p0_gates._tail_swap_spec(sp)
        if k_refs == 2:
            assert (sw_idx, sw_key, sw_slot_lbl) == (1, "B_prime", "B")
        else:
            assert (sw_idx, sw_key, sw_slot_lbl) == (2, "C_prime", "C")
        sw_nodes = list(base_nodes)
        sw_nodes[sw_idx] = sp[sw_key]
        for node in sw_nodes:
            v512 = node["variants"]["512"]
            assert v512["image"] is not None
            assert isinstance(v512["rgb_sha"], str) and len(v512["rgb_sha"]) > 0
        unchanged = [k for k in range(k_refs) if k != sw_idx]
        assert len(unchanged) == k_refs - 1
    assert {"swap2", "swap3"}.issubset(seen_ids)

    for rel in ("h20_suite/h8_p0_gates.py", "h20_suite/h9_qwen_lightning8.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'sp["B_prime"]' not in src
