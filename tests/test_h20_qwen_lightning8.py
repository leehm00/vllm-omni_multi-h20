# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen-Image-Edit-2509-Lightning-8Step (Track A/B/C integration contracts)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite import _worker_v2, env_paths
from h20_suite.env_paths import DEFAULT_QWEN_LIGHTNING_LORA_NAME, discover_environment, find_qwen_lightning_lora
from h20_suite.online_selector import OnlineDecision, OnlineSelectorConfig
from h20_suite.qwen_runtime import (
    QWEN_LIGHTNING8_BRANCHES,
    QWEN_LIGHTNING8_STEPS,
    build_qwen_lightning8_scheduler,
    build_qwen_schedule,
    fuse_qwen_lightning_lora_into_transformer,
    mutate_qwen_schedule_from_decision,
)
from scripts.summarize_h20_v2 import summarize_v2_run_directory

H9QL_SHARDS = (
    "H9QL_cal",
    "H9QL_val",
    "H9QL_f36_a",
    "H9QL_f36_b",
    "H9QL_pub",
    "H9QL_scale",
    "H9QL_mech_oracle",
)


def test_find_qwen_lightning_lora_override_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QWEN_LIGHTNING_LORA", raising=False)
    override_file = tmp_path / "custom_lightning.safetensors"
    override_file.write_bytes(b"override")

    qwen_dir = tmp_path / "Qwen-Image-Edit-2509"
    qwen_dir.mkdir(parents=True)
    local_lora = qwen_dir / DEFAULT_QWEN_LIGHTNING_LORA_NAME
    local_lora.write_bytes(b"local")

    # 1. Explicit override wins
    assert find_qwen_lightning_lora(override=override_file, qwen_model_path=qwen_dir) == override_file.resolve()

    # 2. Environment variable override wins over defaults
    env_file = tmp_path / "env_lightning.safetensors"
    env_file.write_bytes(b"env")
    monkeypatch.setenv("QWEN_LIGHTNING_LORA", str(env_file))
    assert find_qwen_lightning_lora(qwen_model_path=qwen_dir) == env_file.resolve()
    monkeypatch.delenv("QWEN_LIGHTNING_LORA", raising=False)

    # 3. Default H20 path is prioritized ahead of qwen_model_path fallback
    expected_h20_default = f"/data7/homie/models/Qwen-Image-Edit-2509/{DEFAULT_QWEN_LIGHTNING_LORA_NAME}"
    seen_candidates: list[list[str]] = []

    def _fake_first_existing(cands):
        seen_candidates.append([str(c) for c in cands if c is not None])
        for c in cands:
            if c is None:
                continue
            if str(Path(str(c)).expanduser()) == expected_h20_default:
                return override_file.resolve()
        return None

    monkeypatch.setattr(env_paths, "_first_existing_file", _fake_first_existing)
    assert find_qwen_lightning_lora(qwen_model_path=qwen_dir) == override_file.resolve()
    assert expected_h20_default in seen_candidates[-1]
    assert str(local_lora) in seen_candidates[-1]
    assert seen_candidates[-1].index(expected_h20_default) < seen_candidates[-1].index(str(local_lora))

    # 4. Real filesystem fallback to qwen_model_path when host default paths are absent
    monkeypatch.undo()
    monkeypatch.delenv("QWEN_LIGHTNING_LORA", raising=False)
    orig_is_file = Path.is_file

    def _mask_host_defaults(self: Path) -> bool:
        if str(self).startswith(("/data7/homie/models/", "/mnt/sda1/models/")):
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _mask_host_defaults)
    assert find_qwen_lightning_lora(qwen_model_path=qwen_dir) == local_lora.resolve()

    env_info = discover_environment(qwen_lightning_lora_override=override_file)
    assert env_info["qwen_lightning_lora"] == str(override_file.resolve())


def _make_dummy_transformer() -> nn.Module:
    torch.manual_seed(1234)
    block = SimpleNamespace(
        attn=SimpleNamespace(
            to_q=nn.Linear(8, 8, bias=True, dtype=torch.float32),
            to_k=nn.Linear(8, 8, bias=True, dtype=torch.float32),
        )
    )
    mod = nn.Module()
    mod.transformer_blocks = nn.ModuleList([nn.Module()])
    mod.transformer_blocks[0].attn = nn.Module()
    mod.transformer_blocks[0].attn.to_q = block.attn.to_q
    mod.transformer_blocks[0].attn.to_k = block.attn.to_k
    return mod


def test_fuse_qwen_lightning_lora_peft_kohya_diff_and_unmatched(tmp_path: Path) -> None:
    # 1. PEFT format: lora_A / lora_B
    tr_peft = _make_dummy_transformer()
    w0_q = tr_peft.transformer_blocks[0].attn.to_q.weight.detach().clone()
    lora_a = torch.randn((4, 8), dtype=torch.float32)
    lora_b = torch.randn((8, 4), dtype=torch.float32)
    peft_path = tmp_path / "peft.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": lora_a,
            "transformer_blocks.0.attn.to_q.lora_B.weight": lora_b,
        },
        str(peft_path),
    )
    fuse_qwen_lightning_lora_into_transformer(tr_peft, peft_path, lora_scale=0.5)
    expected_peft = w0_q + 0.5 * (lora_b @ lora_a)
    max_diff_peft = float((tr_peft.transformer_blocks[0].attn.to_q.weight.detach() - expected_peft).abs().max().item())
    assert max_diff_peft <= 1e-6

    # 2. Kohya format: lora_down / lora_up + .alpha
    tr_kohya = _make_dummy_transformer()
    w0_k = tr_kohya.transformer_blocks[0].attn.to_k.weight.detach().clone()
    lora_down = torch.randn((4, 8), dtype=torch.float32)
    lora_up = torch.randn((8, 4), dtype=torch.float32)
    alpha = torch.tensor(8.0, dtype=torch.float32)  # alpha / rank = 8 / 4 = 2.0
    kohya_path = tmp_path / "kohya.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_k.lora_down.weight": lora_down,
            "transformer_blocks.0.attn.to_k.lora_up.weight": lora_up,
            "transformer_blocks.0.attn.to_k.alpha": alpha,
        },
        str(kohya_path),
    )
    fuse_qwen_lightning_lora_into_transformer(tr_kohya, kohya_path, lora_scale=0.75)
    expected_kohya = w0_k + (0.75 * (8.0 / 4.0)) * (lora_up @ lora_down)
    max_diff_kohya = float((tr_kohya.transformer_blocks[0].attn.to_k.weight.detach() - expected_kohya).abs().max().item())
    assert max_diff_kohya <= 1e-6

    # 3. Direct diff / diff_b format
    tr_diff = _make_dummy_transformer()
    w0_dq = tr_diff.transformer_blocks[0].attn.to_q.weight.detach().clone()
    b0_dq = tr_diff.transformer_blocks[0].attn.to_q.bias.detach().clone()
    diff_w = torch.randn_like(w0_dq)
    diff_b = torch.randn_like(b0_dq)
    diff_path = tmp_path / "diff.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.diff": diff_w,
            "transformer_blocks.0.attn.to_q.diff_b": diff_b,
        },
        str(diff_path),
    )
    fuse_qwen_lightning_lora_into_transformer(tr_diff, diff_path, lora_scale=1.25)
    max_diff_w = float((tr_diff.transformer_blocks[0].attn.to_q.weight.detach() - (w0_dq + diff_w)).abs().max().item())
    max_diff_b = float((tr_diff.transformer_blocks[0].attn.to_q.bias.detach() - (b0_dq + diff_b)).abs().max().item())
    assert max_diff_w <= 1e-6
    assert max_diff_b <= 1e-6

    # 4. Unmatched keys raise RuntimeError
    tr_bad = _make_dummy_transformer()
    bad_path = tmp_path / "unmatched.safetensors"
    save_file(
        {
            "nonexistent_block.99.attn.to_q.lora_A.weight": lora_a,
            "nonexistent_block.99.attn.to_q.lora_B.weight": lora_b,
        },
        str(bad_path),
    )
    with pytest.raises(RuntimeError):
        fuse_qwen_lightning_lora_into_transformer(tr_bad, bad_path, lora_scale=1.0)


def test_build_qwen_lightning8_scheduler_config() -> None:
    assert QWEN_LIGHTNING8_STEPS == 8
    assert QWEN_LIGHTNING8_BRANCHES == 1
    sched = build_qwen_lightning8_scheduler()
    assert sched.config.time_shift_type == "exponential"
    assert float(sched.config.base_shift) == pytest.approx(math.log(3), rel=1e-6, abs=1e-7)
    assert float(sched.config.max_shift) == pytest.approx(math.log(3), rel=1e-6, abs=1e-7)
    assert sched.config.shift_terminal is None


def test_qwen_lightning8_schedules_and_28step_backward_compat() -> None:
    # 8-step branches=1 schedules
    s_late50 = build_qwen_schedule("Cross-SameStep-Late50", 2, steps=8, branches=1)
    assert s_late50.steps == 8
    assert s_late50.branches == 1
    assert all(s_late50.actions[s][0][k] == "fresh" for s in range(4) for k in range(2))
    assert all(s_late50.actions[s][0][k] == "cross" and s_late50.origins[s][0][k] == s for s in range(4, 8) for k in range(2))

    s_within = build_qwen_schedule("Within-Late50", 2, steps=8, branches=1)
    assert all(s_within.actions[s][0][k] == "fresh" for s in range(4) for k in range(2))
    assert all(s_within.actions[s][0][k] == "within" and s_within.origins[s][0][k] == 3 for s in range(4, 8) for k in range(2))

    s_late25 = build_qwen_schedule("Cross-SameStep-Late25", 2, steps=8, branches=1)
    assert all(s_late25.actions[s][0][k] == "fresh" for s in range(6) for k in range(2))
    assert all(s_late25.actions[s][0][k] == "cross" and s_late25.origins[s][0][k] == s for s in range(6, 8) for k in range(2))

    # mutate_qwen_schedule_from_decision: late25 -> step 6 for 8-step, and strided origins
    base8 = build_qwen_schedule("Native", 2, steps=8, branches=1)
    dec_l25 = OnlineDecision({0: 0.4, 1: 0.4}, 0, 1.0, (0, 1), (), "late25")
    cfg8 = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=2,
        probe_layers=(0,),
        tau_reuse=0.3,
        tau_fallback=0.6,
        reuse_start_cross=4,
        within_anchor_step=3,
        anchor_step_stride=1,
    )
    mut_l25 = mutate_qwen_schedule_from_decision(base8, dec_l25, cfg8)
    assert all(mut_l25.actions[s][0][k] == "fresh" for s in range(6) for k in range(2))
    assert mut_l25.actions[6][0] == ("cross", "cross")
    assert mut_l25.actions[7][0] == ("cross", "cross")

    dec_reuse = OnlineDecision({0: 0.1, 1: 0.1}, 0, 1.0, (0, 1), (), "none")
    cfg8_strided = OnlineSelectorConfig.from_dict({**cfg8.to_dict(), "anchor_step_stride": 2})
    mut_strided = mutate_qwen_schedule_from_decision(base8, dec_reuse, cfg8_strided)
    assert [mut_strided.origins[s][0][0] for s in range(4, 8)] == [4, 4, 6, 6]

    # 28-step backward compatibility
    s28_l50 = build_qwen_schedule("Cross-SameStep-Late50", 2, steps=28, branches=2)
    assert s28_l50.actions[14][0] == ("fresh", "fresh")
    assert s28_l50.actions[15][0] == ("cross", "cross")
    assert s28_l50.actions[27][1] == ("cross", "cross")

    s28_w50 = build_qwen_schedule("Within-Late50", 2, steps=28, branches=2)
    assert s28_w50.actions[14][0] == ("fresh", "fresh")
    assert s28_w50.actions[15][0] == ("within", "within")
    assert s28_w50.origins[15][0] == (14, 14)

    s28_l25 = build_qwen_schedule("Cross-SameStep-Late25", 2, steps=28, branches=2)
    assert s28_l25.actions[21][0] == ("fresh", "fresh")
    assert s28_l25.actions[22][0] == ("cross", "cross")

    base28 = build_qwen_schedule("Native", 2, steps=28, branches=2)
    cfg28 = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=7,
        probe_layers=(0,),
        tau_reuse=0.3,
        tau_fallback=0.6,
        reuse_start_cross=15,
    )
    mut28_l25 = mutate_qwen_schedule_from_decision(base28, dec_l25, cfg28)
    assert mut28_l25.actions[21][0] == ("fresh", "fresh")
    assert mut28_l25.actions[22][0] == ("cross", "cross")


def test_h9ql_worker_specs_orchestrator_and_launchers_dry_run(tmp_path: Path) -> None:
    for sid in H9QL_SHARDS:
        assert sid in _worker_v2.SHARD_SPECS
        assert _worker_v2.SHARD_SPECS[sid][0] == "h20_suite.h9_qwen_lightning8"

    import struct

    fake_lora = tmp_path / "ql8.safetensors"
    hdr = b'{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
    fake_lora.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)

    # 1. Direct run_h20_v2 --dry-run
    p_v2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "h20_suite.run_h20_v2",
            "--mode",
            "smoke",
            "--shards",
            *H9QL_SHARDS,
            "--qwen-lightning-lora",
            str(fake_lora),
            "--skip-qwen-lightning",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    plan_v2 = json.loads(p_v2.stdout)
    assert plan_v2["stage1_shards"] == ["H9QL_cal"]
    assert set(plan_v2["stage2_shards"]) == set(H9QL_SHARDS[1:])
    assert plan_v2["skip_qwen_lightning"] is True
    assert plan_v2["qwen_lightning_lora"] == str(fake_lora)
    assert plan_v2["env"]["qwen_lightning_lora"] == str(fake_lora.resolve())

    # 2. scripts/run_h20_qwen_lightning8.sh --dry-run
    p_ql = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_h20_qwen_lightning8.sh"),
            "--mode",
            "smoke",
            "--qwen-lightning-lora",
            str(fake_lora),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env={"PATH": "/usr/bin:/bin", "PYTHON_BIN": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    plan_ql = json.loads(p_ql.stdout)
    assert plan_ql["stage1_shards"] == ["H9QL_cal"]
    assert set(plan_ql["stage2_shards"]) == set(H9QL_SHARDS[1:])

    # 3. scripts/run_h20_matrix_closure.sh --dry-run + passthrough flags
    p_mc = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_h20_matrix_closure.sh"),
            "--mode",
            "smoke",
            "--qwen-lightning-lora",
            str(fake_lora),
            "--skip-qwen-lightning",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env={"PATH": "/usr/bin:/bin", "PYTHON_BIN": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    plan_mc = json.loads(p_mc.stdout)
    all_mc = set(plan_mc["stage1_shards"]) | set(plan_mc["stage2_shards"])
    assert set(H9QL_SHARDS).issubset(all_mc)
    assert "H9QL_cal" in plan_mc["stage1_shards"]
    assert plan_mc["skip_qwen_lightning"] is True
    assert plan_mc["qwen_lightning_lora"] == str(fake_lora)


def test_summarize_v2_renders_qwen_lightning8_across_all_five_tables_and_p0(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ql8"

    def _eval_rows(case_id: str, round_idx: int) -> list[dict[str, object]]:
        eid = f"{case_id}_r{round_idx}"
        return [
            {
                "eval_id": eid,
                "case_id": case_id,
                "round_idx": round_idx,
                "category": "multi_object",
                "arm": "Native",
                "psnr": 999.0,
                "mse": 0.0,
                "exact_match": True,
                "lpips": 0.0,
                "e2e_speedup": 1.0,
                "mac_speedup": 1.0,
            },
            {
                "eval_id": eid,
                "case_id": case_id,
                "round_idx": round_idx,
                "category": "multi_object",
                "arm": "Online-PerRef-FullSystem",
                "psnr": 32.4,
                "mse": 0.00058,
                "exact_match": False,
                "lpips": 0.019,
                "e2e_speedup": 1.27,
                "mac_speedup": 1.38,
            },
        ]

    shards = {
        "H9QL_cal": {
            "shard": "H9QL_cal",
            "status": "ok",
            "steps": 8,
            "calibration": {
                "steps": 8,
                "online_cross": {"tau_reuse": 0.25, "tau_fallback": 0.55, "always_keep_top1_fresh_if_hetero": 1.2},
                "cache_dit": {"safe_thresh": 0.05, "fast_thresh": 0.1},
                "toca": {"safe_fresh_ratio": 0.5},
                "teacache": {"safe_thresh": 0.06, "conservative_thresh": 0.03},
            },
        },
        "H9QL_val": {
            "shard": "H9QL_val",
            "status": "ok",
            "val12": {"rows": _eval_rows("v1", 1)},
            "r5_sessions": [
                {
                    "model": "qwen-lightning8",
                    "case_id": "dev_mo2",
                    "k_refs": 2,
                    "rounds": 5,
                    "arm": "Online-PerRef-FullSystem",
                    "cum_total_s": 3.5,
                    "amortized_speedup": 1.31,
                    "break_even_round": 2,
                    "mean_lpips": 0.021,
                    "worst_lpips": 0.028,
                    "fallback_rate": 0.0,
                    "e2e_speedup": 1.31,
                    "mac_speedup": 1.40,
                    "lpips": 0.021,
                    "psnr": 31.8,
                }
            ],
        },
        "H9QL_f36_a": {"shard": "H9QL_f36_a", "status": "ok", "rows": _eval_rows("f1", 1)},
        "H9QL_f36_b": {"shard": "H9QL_f36_b", "status": "ok", "rows": _eval_rows("f19", 2)},
        "H9QL_pub": {
            "shard": "H9QL_pub",
            "status": "ok",
            "rows": [
                {
                    "dataset": "MagicBrush",
                    "protocol": "FixedOrig-MultiRound",
                    "case_id": "mb_0",
                    "arm": "Online-PerRef-FullSystem",
                    "psnr": 31.2,
                    "lpips": 0.023,
                    "e2e_speedup": 1.19,
                    "mac_speedup": 1.25,
                    "amortized_speedup": 1.19,
                    "c1_hit_rate": 1.0,
                    "fallback_rate": 0.0,
                }
            ],
        },
        "H9QL_scale": {
            "shard": "H9QL_scale",
            "status": "ok",
            "prompt_contract": "refinement_append",
            "rows": [
                {
                    "resolution": 512,
                    "k_refs": 2,
                    "case_id": "dev_k2",
                    "arm": "Online-PerRef-FullSystem",
                    "prompt_contract": "refinement_append",
                    "psnr": 32.0,
                    "lpips": 0.020,
                    "e2e_speedup": 1.24,
                    "mac_speedup": 1.33,
                    "bank_bf16_mib": 64.0,
                    "bank_int8_mib": 32.0,
                    "h2d_mib": 16.0,
                    "peak_vram_mib": 42000.0,
                }
            ],
        },
        "H9QL_mech_oracle": {
            "shard": "H9QL_mech_oracle",
            "status": "ok",
            "drift_summary": {"mean_delta_c_k": 0.22, "mean_delta_t_anchor_k": 0.11, "mean_delta_t_adj1_k": 0.03},
            "oracle_summary": {"gate_verdict": "PROCEED_3WAY_MIX"},
            "kv_sketch_diagnostic": {"n_cases": 4, "top1_accuracy": {"kv_mean": 0.75}},
        },
    }
    for sid, obj in shards.items():
        sd = run_dir / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps(obj), encoding="utf-8")

    out = summarize_v2_run_directory(run_dir)
    model_name = "Qwen-Image-Edit-2509-Lightning-8Step"

    matrix_json = json.loads(Path(out["main_matrix_json"]).read_text(encoding="utf-8"))
    assert matrix_json["scale_prompt_contracts"][model_name] == "refinement_append"
    assert len(matrix_json["tables"]) == 5
    for tbl in matrix_json["tables"]:
        ql_rows = [r for r in tbl["rows"] if r["model"] == model_name]
        assert ql_rows, f"Missing {model_name} in {tbl['title']}"
        assert any(r["n"] > 0 for r in ql_rows), f"Expected populated rows for {model_name} in {tbl['title']}"

    # RegionE-4Step-NoAVD must be marked structurally N/A for Lightning-8Step
    t1_na = [
        r
        for r in matrix_json["tables"][0]["rows"]
        if r["model"] == model_name and r["method"] == "RegionE-4Step-NoAVD"
    ]
    assert len(t1_na) == 1 and t1_na[0]["na"] is True

    matrix_md = Path(out["main_matrix_md"]).read_text(encoding="utf-8")
    matrix_tex = Path(out["main_matrix_tex"]).read_text(encoding="utf-8")
    assert model_name in matrix_md
    assert model_name in matrix_tex

    assert "p0_gate_report_md" in out and Path(out["p0_gate_report_md"]).is_file()
    p0_md = Path(out["p0_gate_report_md"]).read_text(encoding="utf-8")
    assert "H9QL_mech_oracle" in p0_md
    assert "PROCEED_3WAY_MIX" in p0_md

    sum_md = Path(out["summary_md"]).read_text(encoding="utf-8")
    assert "## H9: Qwen-Image-Edit-2509-Lightning-8Step Full Matrix" in sum_md
    assert "H9QL_cal" in sum_md
    assert "H9QL_scale" in sum_md
    assert "H9QL_mech_oracle" in sum_md
