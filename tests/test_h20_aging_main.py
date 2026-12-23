# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Online-PerRef-Aging main-table backfill (H10A), FLUX.2 handoff_age, and CacheDiT safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.contract import SCARefPlan
from h20_suite.flux2_runtime import (
    Flux2PreRopeStepBank,
    StepExecutionContext,
    _resolve_flux2_ref_source,
    mutate_flux2_plans_from_decision,
)
from h20_suite.h10_aging_main import (
    AGING_ARM,
    COMBINED_AGING_ARM,
    post_handoff_cross_calls,
    post_handoff_cross_steps,
    resolve_frozen_handoff_age,
)
from h20_suite.naive_baselines import DBCacheConfig, run_qwen_online_plus_cachedit
from h20_suite.omnigen2_runtime import run_omnigen2_online_plus_cachedit
from h20_suite.online_selector import OnlineDecision, OnlineSelectorConfig
from h20_suite.qwen_runtime import build_qwen_schedule
from h20_suite.run_h20_v2 import V2_7_AGING_MAIN_SHARDS
from scripts.summarize_h20_v2 import MAIN_TABLE_ARMS, STRUCTURALLY_NA_MODEL_ARMS, summarize_v2_run_directory


def _make_decision(reuse_refs: tuple[int, ...] = (0,), fresh_refs: tuple[int, ...] = (1,), fallback: str = "none") -> OnlineDecision:
    return OnlineDecision(
        per_ref_scores={0: 0.1, 1: 0.5},
        sensitive_ref=1,
        heterogeneity_ratio=5.0,
        reuse_refs=reuse_refs,
        fresh_refs=fresh_refs,
        fallback_mode=fallback,  # type: ignore[arg-type]
        selected_anchor_idx=0,
    )


def _dummy_flux2_ctx(plans: dict[int, SCARefPlan], step_idx: int, *, with_within: bool = True, with_cross: bool = True) -> StepExecutionContext:
    cb = Flux2PreRopeStepBank(payload_dtype="bf16", pin_memory=False) if with_cross else None
    if cb is not None:
        cb.entries[(2, 0, 0)] = (torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))
        cb.entries[(3, 0, 0)] = (torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))
    within_kv = {0: {0: (torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))}} if with_within else {}
    return StepExecutionContext(
        step_idx=step_idx,
        n_txt=1,
        n_out=2,
        ref_tokens=[2, 2],
        active_refs=[0, 1],
        active_ref_slices={0: (2, 4), 1: (4, 6)},
        capture_refs=set(),
        retired_refs=set(),
        reused_refs_by_layer={0: [0]},
        within_capture_refs=set(),
        within_kv_by_ref=within_kv,
        cross_bank=cb,
        capture_bank=None,
        capture_stream=None,
        supply_mode="async_h2d_int8",
        ref_rotary_native={},
        ref_rotary_f32={},
        token_masks={},
        resident_gpu_bank={},
        ring_buf=None,
        slot_pool=None,
        use_triton=False,
        total_layers=4,
        plans=plans,
    )


def test_scarefplan_within_reuse_steps_validation_and_from_obj() -> None:
    p_default = SCARefPlan(ref_idx=0, reuse_steps=[2, 3])
    assert p_default.within_reuse_steps == []

    p_tuple = SCARefPlan(ref_idx=0, reuse_steps=(3, 2, 2), within_reuse_steps=(2, 2))  # type: ignore[arg-type]
    assert p_tuple.reuse_steps == [2, 3]
    assert p_tuple.within_reuse_steps == [2]

    p_rt = SCARefPlan.from_obj(p_tuple.as_policy_dict(), ref_idx=0)
    assert p_rt.within_reuse_steps == [2]

    p_legacy = SCARefPlan.from_obj({"ref_idx": 1, "reuse_steps": [3]}, ref_idx=1)
    assert p_legacy.within_reuse_steps == []

    with pytest.raises(ValueError, match="within_reuse_steps"):
        SCARefPlan(ref_idx=0, within_reuse_steps=[-1])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("h_age", "exp_within", "exp_src_round", "exp_anc_step", "exp_s2_src", "exp_s3_src"),
    [
        (0, [], 0, None, ("cross", 2), ("cross", 3)),
        (1, [2], 0, None, ("within", 1), ("cross", 3)),
        (2, [2, 3], None, 1, ("within", 1), ("within", 1)),
    ],
)
def test_flux2_mutate_and_resolve_handoff_age(
    h_age: int,
    exp_within: list[int],
    exp_src_round: int | None,
    exp_anc_step: int | None,
    exp_s2_src: tuple[str, int],
    exp_s3_src: tuple[str, int],
) -> None:
    hashes = ["h0", "h1"]
    plans = {
        0: SCARefPlan(ref_idx=0, ref_sha256="h0"),
        1: SCARefPlan(ref_idx=1, ref_sha256="h1"),
    }
    cfg = OnlineSelectorConfig(model="flux2", mode="cross", probe_step=1, reuse_start_cross=2, handoff_age=h_age)
    mutate_flux2_plans_from_decision(plans, hashes, _make_decision(), cfg, num_inference_steps=4)

    assert plans[0].reuse_steps == [2, 3]
    assert plans[0].within_reuse_steps == exp_within
    assert plans[0].source_round == exp_src_round
    assert plans[0].anchor_step == exp_anc_step
    assert plans[1].reuse_steps == []
    assert plans[1].within_reuse_steps == []

    assert _resolve_flux2_ref_source(_dummy_flux2_ctx(plans, 2), 0, 0) == exp_s2_src
    assert _resolve_flux2_ref_source(_dummy_flux2_ctx(plans, 3), 0, 0) == exp_s3_src

    # Fallback clears within_reuse_steps
    mutate_flux2_plans_from_decision(plans, hashes, _make_decision((), (0, 1), "full_fresh"), cfg, num_inference_steps=4)
    assert plans[0].reuse_steps == []
    assert plans[0].within_reuse_steps == []


def test_qwen_cachedit_aging_force_steps_and_active_sig(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _DummyCtxMgr:
        def __enter__(self):
            return SimpleNamespace(summary=lambda: {"effective_mac_speedup": 1.15, "skip_rate": 0.2})

        def __exit__(self, *_args: Any) -> bool:
            return False

    def _fake_install(_model: Any, **kwargs: Any):
        captured.update(kwargs)
        return _DummyCtxMgr()

    monkeypatch.setattr("h20_suite.naive_baselines.install_qwen_cachedit", _fake_install)

    sched = build_qwen_schedule("Native", 2, steps=28, branches=2)
    fake_rt = SimpleNamespace(
        model=SimpleNamespace(),
        cfg=4.0,
        pipe=SimpleNamespace(_execution_device=torch.device("cpu")),
        _active_ctx=SimpleNamespace(schedule=sched, call=0, group_sizes=[10, 5, 5], ring_buf=None),
        generate=lambda *args, **kwargs: (None, None, {"theoretical_macs_speedup": 1.25}),
    )
    dc_cfg = DBCacheConfig(fn_blocks=4, bn_blocks=4, max_warmup_steps=4, max_continuous_cached_steps=2, residual_diff_threshold=0.08)

    # h=0 preserves original behavior
    cfg_h0 = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=4, reuse_start_cross=15, handoff_age=0)
    run_qwen_online_plus_cachedit(
        fake_rt, images=[object(), object()], image_hashes=["h0", "h1"], prompt="p", seed=1, cross_bank=None, sketch_banks=[],  # type: ignore[list-item]
        cross_cfg=cfg_h0, dbcache_cfg=dc_cfg, num_steps=28, branches=2,
    )
    assert captured["force_compute_steps"] == frozenset({4})
    assert len(captured["active_sig_fn"]()) == 2

    # h=6 forces probe(4), anc(14, 21), start(15, 22), handoff(21) and includes ref kind in active_sig
    cfg_h6 = OnlineSelectorConfig(model="qwen", mode="cross", probe_step=4, reuse_start_cross=15, handoff_age=6)
    run_qwen_online_plus_cachedit(
        fake_rt, images=[object(), object()], image_hashes=["h0", "h1"], prompt="p", seed=1, cross_bank=None, sketch_banks=[],  # type: ignore[list-item]
        cross_cfg=cfg_h6, dbcache_cfg=dc_cfg, num_steps=28, branches=2,
    )
    assert {4, 14, 15, 21, 22}.issubset(captured["force_compute_steps"])
    assert len(captured["active_sig_fn"]()) == 3


def test_omnigen2_cachedit_aging_force_steps() -> None:
    seen_ctrls: list[dict[str, Any]] = []

    class _FakeOmniRT:
        def __init__(self) -> None:
            self.pipe = SimpleNamespace(device=torch.device("cpu"))
            self.model = SimpleNamespace(layers=[object()] * 32)
            self._dbcache_ctrl: dict[str, Any] | None = None

        def generate(self, *_args: Any, **_kwargs: Any):
            assert self._dbcache_ctrl is not None
            seen_ctrls.append(dict(self._dbcache_ctrl))
            return None, None, {"theoretical_macs_speedup": 1.3}

    rt = _FakeOmniRT()
    dc_cfg = DBCacheConfig(fn_blocks=4, bn_blocks=4, max_warmup_steps=4, max_continuous_cached_steps=2, residual_diff_threshold=0.08)
    cfg_h8 = OnlineSelectorConfig(model="omnigen2", mode="cross", probe_step=7, reuse_start_cross=14, handoff_age=8)
    run_omnigen2_online_plus_cachedit(
        rt, images=[object(), object()], image_hashes=["h0", "h1"], prompt="p", seed=1, cross_bank=None, sketch_banks=[],  # type: ignore[arg-type,list-item]
        cross_cfg=cfg_h8, dbcache_cfg=dc_cfg, num_inference_steps=28,
    )
    assert rt._dbcache_ctrl is None
    assert {7, 13, 14, 20, 21, 22}.issubset(seen_ctrls[0]["force_steps"])


def test_post_handoff_cross_steps_and_resolve_frozen_handoff_age(tmp_path: Path) -> None:
    assert post_handoff_cross_steps(15, 6, 28) == tuple(range(21, 28))
    assert post_handoff_cross_steps(14, 8, 28) == tuple(range(22, 28))
    assert post_handoff_cross_steps(2, 1, 4) == (3,)
    # Metadata-only fallback step when handoff covers all remaining steps
    assert post_handoff_cross_steps(2, 2, 4) == (3,)
    assert post_handoff_cross_calls(4, 3, 8, 1) == (7,)
    assert post_handoff_cross_calls(15, 6, 28, 2) == tuple(s * 2 + b for s in range(21, 28) for b in (0, 1))

    for sid, h_val in (("H8Q_p0_mech_oracle", 6), ("H8O_p0_mech_oracle", 8), ("H9QL_mech_oracle", 3)):
        sd = tmp_path / sid
        sd.mkdir(parents=True)
        (sd / "result.json").write_text(
            json.dumps({"status": "ok", "cal12_handoff_selection": {"n_cal_cases": 4, "selected_h_cal": h_val, "candidates": []}}),
            encoding="utf-8",
        )
    (tmp_path / "frozen_calibration_flux2_aging.json").write_text(
        json.dumps({"n_cal_cases": 4, "selected_h_cal": 1, "candidates": []}),
        encoding="utf-8",
    )
    dummy_out = tmp_path / "H10A_Q_a"
    assert resolve_frozen_handoff_age("qwen", {}, dummy_out)[0] == 6
    assert resolve_frozen_handoff_age("omnigen2", {}, dummy_out)[0] == 8
    assert resolve_frozen_handoff_age("qwen_lightning8", {}, dummy_out)[0] == 3
    assert resolve_frozen_handoff_age("flux2", {}, dummy_out)[0] == 1
    assert resolve_frozen_handoff_age("qwen", {"handoff_age_override": 2}, dummy_out)[:2] == (2, "override")


def test_summarize_merges_h10a_aging_shards_without_disturbing_native(tmp_path: Path) -> None:
    assert AGING_ARM in MAIN_TABLE_ARMS
    assert COMBINED_AGING_ARM in MAIN_TABLE_ARMS
    assert ("FLUX.2-klein-4B", COMBINED_AGING_ARM) in STRUCTURALLY_NA_MODEL_ARMS
    assert len(V2_7_AGING_MAIN_SHARDS) == 7

    def _dump(sid: str, obj: dict[str, Any]) -> None:
        sd = tmp_path / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", **obj}), encoding="utf-8")

    # Frozen baseline shard with Native + Online-PerRef-FullSystem + Combined
    _dump("H6Q_f36_ortho_a", {"rows": [
        {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2, "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "total_request_s": 20.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2, "arm": "Online-PerRef-FullSystem", "psnr": 28.0, "mse": 0.00158, "lpips": 0.040, "total_request_s": 16.0, "e2e_speedup": 1.25, "mac_speedup": 1.25},
        {"eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2, "arm": "Combined-Online+CacheDiT", "psnr": 27.0, "mse": 0.00200, "lpips": 0.052, "total_request_s": 14.0, "e2e_speedup": 1.43, "mac_speedup": 1.41},
    ]})
    _dump("H4BQ_val", {"val12": {"rows": [
        {"eval_id": "v0_p1", "case_id": "v0", "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "total_request_s": 20.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
    ]}, "r5_sessions": [
        {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "Native", "cum_total_s": 100.0, "mse_psnr": 999.0, "exact_match_rate": 1.0, "mean_lpips": 0.0, "worst_lpips": 0.0, "amortized_speedup": 1.0, "mac_speedup": 1.0, "break_even_round": None, "fallback_rate": 0.0},
    ]})
    _dump("H10A_Q_a", {
        "model": "qwen-2509",
        "handoff_age": 6,
        "handoff_age_source": "H8Q_p0_mech_oracle/result.json",
        "rows": [
            {
                "eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2,
                "arm": AGING_ARM, "psnr": 30.0, "mse": 0.001, "lpips": 0.028,
                "total_request_s": 16.0, "native_total_request_s": 20.0, "e2e_speedup": 1.25, "mac_speedup": 1.25,
                "handoff_age": 6, "h2d_mib": 7200.0, "h2d_wait_ms": 68.0, "cross_ram_saving_pct": 55.1, "bank_int8_mib": 2400.0,
            },
            {
                "eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2,
                "arm": COMBINED_AGING_ARM, "psnr": 28.5, "mse": 0.0014, "lpips": 0.041,
                "total_request_s": 14.0, "native_total_request_s": 20.0, "e2e_speedup": 1.43, "mac_speedup": 1.41,
                "handoff_age": 6, "h2d_mib": 5100.0, "h2d_wait_ms": 48.0, "cross_ram_saving_pct": 55.1, "bank_int8_mib": 2400.0,
            },
        ],
        "val12": {"rows": [
            {
                "eval_id": "v0_p1", "case_id": "v0", "arm": AGING_ARM, "psnr": 30.5, "mse": 0.0009, "lpips": 0.027,
                "total_request_s": 16.0, "native_total_request_s": 20.0, "e2e_speedup": 1.25, "mac_speedup": 1.25,
                "handoff_age": 6, "h2d_mib": 7000.0, "h2d_wait_ms": 65.0, "cross_ram_saving_pct": 55.1, "bank_int8_mib": 2400.0,
            },
        ]},
        "r5_sessions": [
            {"case_id": "dev_mo2", "arm": AGING_ARM, "mse_psnr": 31.5, "mean_lpips": 0.015, "amortized_speedup": 1.12, "mac_speedup": 1.14},
        ],
    })
    # FLUX2 shard emits Online-PerRef-Aging only; Combined-Online-Aging+CacheDiT must be N/A
    _dump("H10A_F", {
        "model": "flux2-klein-4b",
        "handoff_age": 1,
        "handoff_age_source": "cal12_inline_flux2",
        "rows": [
            {
                "eval_id": "c0_r1", "case_id": "c0", "round_idx": 1, "category": "multi_object", "k_refs": 2,
                "arm": AGING_ARM, "psnr": 27.5, "mse": 0.0018, "lpips": 0.024,
                "total_request_s": 0.65, "native_total_request_s": 1.0, "e2e_speedup": 1.54, "mac_speedup": 1.31,
                "handoff_age": 1, "h2d_mib": 320.0, "h2d_wait_ms": 0.5, "cross_ram_saving_pct": 50.0, "bank_int8_mib": 320.0,
            },
        ],
        "val12": {"rows": []},
        "r5_sessions": [],
    })

    out = summarize_v2_run_directory(tmp_path)
    matrix = json.loads(out["main_matrix_json"].read_text(encoding="utf-8"))
    t1_rows = matrix["tables"][0]["rows"]
    t2_rows = matrix["tables"][1]["rows"]
    t4_rows = matrix["tables"][3]["rows"]

    q_nat = next(r for r in t1_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Native")
    assert q_nat["n"] == 1
    q_ag = next(r for r in t1_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == AGING_ARM)
    assert q_ag["n"] == 1
    assert abs(q_ag["lpips"] - 0.028) < 1e-4
    assert abs(q_ag["e2e_speedup_ratio_of_sums"] - 1.25) < 1e-4

    f_ag = next(r for r in t1_rows if r["model"] == "FLUX.2-klein-4B" and r["arm"] == AGING_ARM)
    assert f_ag["n"] == 1
    assert abs(f_ag["e2e_speedup_ratio_of_sums"] - (1.0 / 0.65)) < 1e-3
    f_cb_na = next(r for r in t1_rows if r["model"] == "FLUX.2-klein-4B" and r["arm"] == COMBINED_AGING_ARM)
    assert f_cb_na["na"] is True

    assert next(r for r in t2_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == AGING_ARM)["n"] == 1
    assert next(r for r in t4_rows if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == AGING_ARM)["n"] == 1

    supp = json.loads(out["supplementary_json"].read_text(encoding="utf-8"))
    s2_cmps = {(r[0], r[1]) for r in supp["tables"]["S2_paired_significance"]["rows"]}
    assert ("Qwen-Image-Edit-2509", f"{AGING_ARM} vs Online-PerRef-FullSystem") in s2_cmps
    assert ("Qwen-Image-Edit-2509", f"{COMBINED_AGING_ARM} vs Combined-Online+CacheDiT") in s2_cmps
    assert "S10_aging_system_savings" in supp["tables"]
    assert len(supp["tables"]["S10_aging_system_savings"]["rows"]) == 3

    sum_md = out["summary_md"].read_text(encoding="utf-8")
    assert "## H10: Online-PerRef-Aging Main-Table Backfill" in sum_md
    assert "H10A_Q_a" in sum_md
    assert "H10A_F" in sum_md
