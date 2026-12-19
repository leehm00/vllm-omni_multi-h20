# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the OmniGen2 runtime and dense H20 matrix closure."""

from __future__ import annotations

import ast
import importlib.util
import json
import inspect
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite import fused_int8_rope
from h20_suite.fused_int8_rope import encode_pre_rope_grouped_int8, freqs_cis_to_cos_sin, triton_int8_dequant_rope_k_and_v_scatter
from h20_suite.public_datasets import load_imgedit_sessions
from h20_suite.run_h20_v2 import ALL_V2_3_SHARDS, parse_args
from scripts.summarize_h20_v2 import summarize_v2_run_directory


def test_keyword_arguments_match_local_function_signatures() -> None:
    """Catch direct local-call keyword drift, including the historical H2Q regression."""
    for path in sorted((REPO_ROOT / "h20_suite").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        signatures: dict[str, set[str] | None] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
                signatures[node.name] = None if node.args.kwarg is not None else names
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            allowed = signatures.get(node.func.id)
            if allowed is None:
                continue
            supplied = {kw.arg for kw in node.keywords if kw.arg is not None}
            unknown = supplied - allowed
            assert not unknown, f"{path.name}:{node.lineno} {node.func.id} got unknown kwargs {sorted(unknown)}"


def test_fused_rope_omnigen2_gqa_geometry_and_offsets() -> None:
    torch.manual_seed(7)
    k = torch.randn((1, 11, 7, 120), dtype=torch.float32)
    v = torch.randn_like(k)
    pkt = encode_pre_rope_grouped_int8(k, v, layout="qwen", group_size=30)
    freqs = torch.polar(torch.ones((1, 16, 60)), torch.randn((1, 16, 60)))
    cos, sin = freqs_cis_to_cos_sin(freqs)
    assert cos.shape == (16, 120)
    out_k = torch.zeros((1, 17, 7, 120), dtype=torch.float32)
    out_v = torch.zeros_like(out_k)
    triton_int8_dequant_rope_k_and_v_scatter(
        pkt.k_int8,
        pkt.k_scale,
        pkt.v_int8,
        pkt.v_scale,
        cos,
        sin,
        out_k,
        out_v,
        layout="qwen",
        group_size=30,
        dst_offset=3,
        rope_offset=2,
        use_triton=False,
    )
    assert torch.isfinite(out_k[:, 3:14]).all()
    assert torch.isfinite(out_v[:, 3:14]).all()
    if torch.cuda.is_available() and fused_int8_rope.triton_available():
        dev = torch.device("cuda")
        triton_int8_dequant_rope_k_and_v_scatter(
            pkt.k_int8.cuda(), pkt.k_scale.cuda(), pkt.v_int8.cuda(), pkt.v_scale.cuda(),
            cos.cuda(), sin.cuda(), out_k.cuda(), out_v.cuda(), layout="qwen", group_size=30,
            dst_offset=3, rope_offset=2, use_triton=True,
        )


def test_omnigen2_micro_class_and_frontend_cache_isolation() -> None:
    source = Path("/mnt/sda1/models/OmniGen2/transformer/transformer_omnigen2.py")
    if not source.is_file():
        pytest.skip("OmniGen2 source model is not installed on this host")
    spec = importlib.util.spec_from_file_location("tiny_omnigen2_transformer", source)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        model = mod.OmniGen2Transformer2DModel(
            hidden_size=240, num_attention_heads=2, num_kv_heads=1,
            axes_dim_rope=(40, 40, 40), num_layers=4, num_refiner_layers=1,
            multiple_of=16, text_feat_dim=32, axes_lens=(32, 32, 32),
        )
    except Exception as exc:  # dependency versions differ between A40 and H20 environments
        pytest.skip(f"tiny OmniGen2 class unavailable: {exc}")
    assert len(model.layers) == 4
    from h20_suite.omnigen2_runtime import OmniGen2ZeroDriftFrontendCache, build_omnigen2_schedule

    cache = OmniGen2ZeroDriftFrontendCache()
    cache._neg_embeds["negative-short"] = torch.zeros(1, 3, 32)
    cache._vit_delegate._vit["positive"] = torch.ones(1, 2, 4)
    assert "negative-short" not in cache.c2_vit
    assert cache._neg_embeds["negative-short"].shape[1] != cache.c2_vit["positive"].shape[1]
    sched = build_omnigen2_schedule("Cross-WholeBundle", 2, steps=10)
    assert sched.steps == 10
    assert sched.actions[5][0][0] == "cross"


def test_flux2_combined_runtime_contract_exposes_dbcache_stats() -> None:
    from h20_suite.flux2_runtime import _run_transformer_step
    from h20_suite.naive_baselines import DBCacheConfig, run_flux2_online_plus_cachedit

    sig = inspect.signature(_run_transformer_step)
    assert {"dbcache_cfg", "dbcache_stats", "dbcache_force_steps"} <= set(sig.parameters)
    assert "online_only_macs_speedup" in inspect.getsource(run_flux2_online_plus_cachedit)
    cfg = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1, residual_diff_threshold=0.1)
    assert cfg.max_continuous_cached_steps == 1


def test_imgedit_loader_does_not_stop_after_singleturn(tmp_path: Path) -> None:
    root = tmp_path / "ImgEdit"
    (root / "Singleturn").mkdir(parents=True)
    (root / "Multiturn").mkdir(parents=True)
    image_path = root / "source.png"
    Image.new("RGB", (8, 8), (20, 30, 40)).save(image_path)
    (root / "Singleturn" / "one.json").write_text(json.dumps({"image": "../source.png", "prompt": "one"}), encoding="utf-8")
    (root / "Multiturn" / "two.json").write_text(
        json.dumps([{"id": "two", "image": "../source.png", "turns": [{"instruction": "one"}, {"instruction": "two"}]}]), encoding="utf-8"
    )
    sessions = load_imgedit_sessions(root, max_sessions=10)
    assert any(len(s.turns) >= 2 for s in sessions)


def test_h20_v2_cli_has_h6_options_and_force_shards() -> None:
    args = parse_args(["--dry-run", "--shards", *ALL_V2_3_SHARDS, "--omnigen2-model", "/tmp/OmniGen2", "--skip-omnigen2", "--force-shards", "H4DF", "H2Q"])
    assert args.omnigen2_model == "/tmp/OmniGen2"
    assert args.skip_omnigen2 is True
    assert args.force_shards == ["H4DF", "H2Q"]
    assert set(ALL_V2_3_SHARDS) <= set(args.shards)


def test_summarizer_writes_dense_matrix_and_aligns_final36(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "RUN_PLAN_V2.json").write_text(json.dumps({"host": "test", "mode": "formal"}), encoding="utf-8")

    def write(sid: str, payload: dict) -> None:
        d = run / sid
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"status": "ok", "shard": sid, "mode": "formal", "finished_at": "now", "rows": [], **payload}), encoding="utf-8")
        (d / "SUMMARY.md").write_text("ok\n", encoding="utf-8")

    def dense_rows(prefix: str, n: int = 3) -> list[dict]:
        rows = []
        for i in range(n):
            for round_idx in (1, 2, 3):
                rows.append({"eval_id": f"{prefix}{i}_r{round_idx}", "case_id": f"{prefix}{i}", "round_idx": round_idx, "arm": "Native", "psnr": 999.0, "mse": 0.0, "lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0})
        return rows

    write("H3FQ_a", {"rows": dense_rows("qa")})
    write("H3FQ_b", {"rows": dense_rows("qb")})
    write("H3FF", {"rows": dense_rows("f")})
    out = summarize_v2_run_directory(run)
    assert out["main_matrix_md"].is_file()
    assert out["main_matrix_tex"].is_file()
    matrix = json.loads(out["main_matrix_json"].read_text(encoding="utf-8"))
    assert len(matrix["tables"]) == 5
    assert matrix["tables"][0]["aligned_points"] == 12
    assert "Table 1" in out["main_matrix_md"].read_text(encoding="utf-8")
    assert "\\begin{table*}" in out["main_matrix_tex"].read_text(encoding="utf-8")
