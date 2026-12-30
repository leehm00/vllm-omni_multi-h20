# SPDX-License-Identifier: Apache-2.0
"""Two-stage multi-GPU CLI orchestrator and preflight validator for Phase-2 (v2) H0-H3 experiments."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._worker_v2 import SHARD_SPECS
from .common import clear_stale_shard_markers, is_completed_shard_result
from .env_paths import REPO_ROOT, default_results_root, discover_environment, list_gpus, select_idle_gpus, utc_now, verify_native_assets, verify_v2_assets, wait_gpu_idle

STAGE1_SHARDS = ("H1Q_cal", "H1F_cal", "H0")
STAGE2_SHARDS = ("H3FQ_a", "H3FQ_b", "H2Q", "H1Q", "H3FF", "H3S", "H2F", "H1F")
ALL_V2_SHARDS = (*STAGE1_SHARDS, *STAGE2_SHARDS)

V2_1_STAGE1_SHARDS = ("H4B_cal_Q", "H4B_cal_F")
V2_1_STAGE2_SHARDS = ("H4BQ_f36_a", "H4BQ_f36_b", "H4BQ_val", "H4BF", "H4DQ", "H4DF")
ALL_V2_1_SHARDS = (*V2_1_STAGE1_SHARDS, *V2_1_STAGE2_SHARDS)

V2_2_PROBE_SHARDS = ("H5Q_probe", "H5Q_scale", "H5F_scale")

V2_3_STAGE1_SHARDS = ("H6O_cal", "H6Q_cal_ortho")
V2_3_STAGE2_SHARDS = (
    "H6Q_f36_ortho_a", "H6Q_f36_ortho_b", "H6F_ortho", "H6Q_scale_all", "H6F_scale_all",
    "H6O_val", "H6O_f36_a", "H6O_f36_b", "H6O_pub", "H6O_scale",
)
ALL_V2_3_SHARDS = (*V2_3_STAGE1_SHARDS, *V2_3_STAGE2_SHARDS)

V2_4_SUPP_SHARDS = ("H7O_ablation", "H7Q_ablation", "H7O_lifecycle", "H7O_audit", "H7F_ablation")
V2_5_P0_GATE_SHARDS = (
    "H8O_p0_val_guard",
    "H8O_p0_mech_oracle",
    "H8Q_p0_mech_oracle",
    "H8Q_p0_sparse_stride",
)
V2_6_QWEN_LIGHTNING8_STAGE1_SHARDS = ("H9QL_cal",)
V2_6_QWEN_LIGHTNING8_STAGE2_SHARDS = (
    "H9QL_val",
    "H9QL_f36_a",
    "H9QL_f36_b",
    "H9QL_pub",
    "H9QL_scale",
    "H9QL_mech_oracle",
)
ALL_V2_6_SHARDS = (*V2_6_QWEN_LIGHTNING8_STAGE1_SHARDS, *V2_6_QWEN_LIGHTNING8_STAGE2_SHARDS)
V2_7_AGING_MAIN_SHARDS = (
    "H10A_Q_a",
    "H10A_Q_b",
    "H10A_QL_a",
    "H10A_QL_b",
    "H10A_O_a",
    "H10A_O_b",
    "H10A_F",
)
V2_8_EXPANDED_SCAN_SMOKE_SHARDS = ("H11_smoke",)
V2_8_EXPANDED_SCAN_STAGE1_SHARDS = ("H11Q_cal_scan", "H11O_cal_scan", "H11QL_cal_scan", "H11F_cal_scan")
V2_8_EXPANDED_SCAN_STAGE2_SHARDS = ("H11Q_val_gate", "H11O_val_gate", "H11QL_val_gate", "H11F_val_gate")
V2_8_EXPANDED_SCAN_STAGE3_SHARDS = (
    "H11Q_f36_a",
    "H11Q_f36_b",
    "H11O_f36_a",
    "H11O_f36_b",
    "H11QL_f36_a",
    "H11QL_f36_b",
    "H11F_f36",
)
ALL_V2_8_SHARDS = (
    *V2_8_EXPANDED_SCAN_SMOKE_SHARDS,
    *V2_8_EXPANDED_SCAN_STAGE1_SHARDS,
    *V2_8_EXPANDED_SCAN_STAGE2_SHARDS,
    *V2_8_EXPANDED_SCAN_STAGE3_SHARDS,
)
V2_9_H12_SMOKE_SHARDS = ("H12_smoke",)
V2_9_H12_STAGE1_SHARDS = (
    "H12Q_refadapt_cal",
    "H12QL_refadapt_cal",
    "H12F_topi_cal",
    "H12Q_topi_cal",
    "H12QL_topi_cal",
    "H12Q_cacheedit_cal",
)
V2_9_H12_STAGE2_SHARDS = (
    "H12Q_refadapt_val",
    "H12Q_refadapt_f36_a",
    "H12Q_refadapt_f36_b",
    "H12QL_refadapt_eval",
    "H12F_topi_eval",
    "H12Q_topi_val",
    "H12Q_topi_f36_a",
    "H12Q_topi_f36_b",
    "H12QL_topi_eval",
    "H12Q_cacheedit_val",
    "H12Q_cacheedit_f36_a",
    "H12Q_cacheedit_f36_b",
    "H12Q21_native_kv",
)
ALL_V2_9_SHARDS = (
    *V2_9_H12_SMOKE_SHARDS,
    *V2_9_H12_STAGE1_SHARDS,
    *V2_9_H12_STAGE2_SHARDS,
)

SHARD_DEPS: dict[str, tuple[str, ...]] = {
    **{sid: () for sid in V2_5_P0_GATE_SHARDS},
    "H9QL_cal": (),
    **{sid: ("H9QL_cal",) for sid in V2_6_QWEN_LIGHTNING8_STAGE2_SHARDS},
    **{sid: () for sid in V2_7_AGING_MAIN_SHARDS},
    "H11_smoke": (),
    **{sid: () for sid in V2_8_EXPANDED_SCAN_STAGE1_SHARDS},
    "H11Q_val_gate": ("H11Q_cal_scan",),
    "H11O_val_gate": ("H11O_cal_scan",),
    "H11QL_val_gate": ("H11QL_cal_scan",),
    "H11F_val_gate": ("H11F_cal_scan",),
    "H11Q_f36_a": ("H11Q_val_gate",),
    "H11Q_f36_b": ("H11Q_val_gate",),
    "H11O_f36_a": ("H11O_val_gate",),
    "H11O_f36_b": ("H11O_val_gate",),
    "H11QL_f36_a": ("H11QL_val_gate",),
    "H11QL_f36_b": ("H11QL_val_gate",),
    "H11F_f36": ("H11F_val_gate",),
    "H12_smoke": (),
    **{sid: () for sid in V2_9_H12_STAGE1_SHARDS},
    "H12Q_refadapt_val": ("H12Q_refadapt_cal",),
    "H12Q_refadapt_f36_a": ("H12Q_refadapt_cal",),
    "H12Q_refadapt_f36_b": ("H12Q_refadapt_cal",),
    "H12QL_refadapt_eval": ("H12QL_refadapt_cal",),
    "H12F_topi_eval": ("H12F_topi_cal",),
    "H12Q_topi_val": ("H12Q_topi_cal",),
    "H12Q_topi_f36_a": ("H12Q_topi_cal",),
    "H12Q_topi_f36_b": ("H12Q_topi_cal",),
    "H12QL_topi_eval": ("H12QL_topi_cal",),
    "H12Q_cacheedit_val": ("H12Q_cacheedit_cal",),
    "H12Q_cacheedit_f36_a": ("H12Q_cacheedit_cal",),
    "H12Q_cacheedit_f36_b": ("H12Q_cacheedit_cal",),
    "H12Q21_native_kv": (),
}
SHARD_EST_MINUTES: dict[str, int] = {
    "H8O_p0_val_guard": 35,
    "H8O_p0_mech_oracle": 45,
    "H8Q_p0_mech_oracle": 60,
    "H8Q_p0_sparse_stride": 30,
    "H9QL_cal": 15,
    "H9QL_val": 20,
    "H9QL_f36_a": 25,
    "H9QL_f36_b": 25,
    "H9QL_pub": 20,
    "H9QL_scale": 20,
    "H9QL_mech_oracle": 25,
    "H10A_Q_a": 25,
    "H10A_Q_b": 25,
    "H10A_QL_a": 10,
    "H10A_QL_b": 10,
    "H10A_O_a": 20,
    "H10A_O_b": 20,
    "H10A_F": 6,
    "H11_smoke": 10,
    "H11Q_cal_scan": 60,
    "H11O_cal_scan": 45,
    "H11QL_cal_scan": 20,
    "H11F_cal_scan": 10,
    "H11Q_val_gate": 25,
    "H11O_val_gate": 20,
    "H11QL_val_gate": 12,
    "H11F_val_gate": 6,
    "H11Q_f36_a": 35,
    "H11Q_f36_b": 35,
    "H11O_f36_a": 25,
    "H11O_f36_b": 25,
    "H11QL_f36_a": 15,
    "H11QL_f36_b": 15,
    "H11F_f36": 8,
    "H12_smoke": 12,
    "H12Q_refadapt_cal": 25,
    "H12QL_refadapt_cal": 10,
    "H12F_topi_cal": 8,
    "H12Q_topi_cal": 25,
    "H12QL_topi_cal": 10,
    "H12Q_cacheedit_cal": 25,
    "H12Q_refadapt_val": 40,
    "H12Q_refadapt_f36_a": 60,
    "H12Q_refadapt_f36_b": 60,
    "H12QL_refadapt_eval": 45,
    "H12F_topi_eval": 25,
    "H12Q_topi_val": 40,
    "H12Q_topi_f36_a": 60,
    "H12Q_topi_f36_b": 60,
    "H12QL_topi_eval": 45,
    "H12Q_cacheedit_val": 45,
    "H12Q_cacheedit_f36_a": 70,
    "H12Q_cacheedit_f36_b": 70,
    "H12Q21_native_kv": 35,
}
SHARD_PREF_GPU: dict[str, str] = {
    "H8O_p0_val_guard": "any_idle",
    "H8O_p0_mech_oracle": "any_idle",
    "H8Q_p0_mech_oracle": "h20_96gb",
    "H8Q_p0_sparse_stride": "h20_96gb",
    **{sid: "h20_96gb" for sid in ALL_V2_6_SHARDS},
    "H10A_Q_a": "h20_96gb",
    "H10A_Q_b": "h20_96gb",
    "H10A_QL_a": "h20_96gb",
    "H10A_QL_b": "h20_96gb",
    "H10A_O_a": "any_idle",
    "H10A_O_b": "any_idle",
    "H10A_F": "any_idle",
    "H11_smoke": "h20_96gb",
    "H11Q_cal_scan": "h20_96gb",
    "H11O_cal_scan": "any_idle",
    "H11QL_cal_scan": "h20_96gb",
    "H11F_cal_scan": "any_idle",
    "H11Q_val_gate": "h20_96gb",
    "H11O_val_gate": "any_idle",
    "H11QL_val_gate": "h20_96gb",
    "H11F_val_gate": "any_idle",
    "H11Q_f36_a": "h20_96gb",
    "H11Q_f36_b": "h20_96gb",
    "H11O_f36_a": "any_idle",
    "H11O_f36_b": "any_idle",
    "H11QL_f36_a": "h20_96gb",
    "H11QL_f36_b": "h20_96gb",
    "H11F_f36": "any_idle",
    "H12_smoke": "h20_96gb",
    "H12Q_refadapt_cal": "h20_96gb",
    "H12QL_refadapt_cal": "h20_96gb",
    "H12F_topi_cal": "any_idle",
    "H12Q_topi_cal": "h20_96gb",
    "H12QL_topi_cal": "h20_96gb",
    "H12Q_cacheedit_cal": "h20_96gb",
    "H12Q_refadapt_val": "h20_96gb",
    "H12Q_refadapt_f36_a": "h20_96gb",
    "H12Q_refadapt_f36_b": "h20_96gb",
    "H12QL_refadapt_eval": "h20_96gb",
    "H12F_topi_eval": "any_idle",
    "H12Q_topi_val": "h20_96gb",
    "H12Q_topi_f36_a": "h20_96gb",
    "H12Q_topi_f36_b": "h20_96gb",
    "H12QL_topi_eval": "h20_96gb",
    "H12Q_cacheedit_val": "h20_96gb",
    "H12Q_cacheedit_f36_a": "h20_96gb",
    "H12Q_cacheedit_f36_b": "h20_96gb",
    "H12Q21_native_kv": "h20_96gb",
}
SHARD_MODEL_NEEDS: dict[str, tuple[str, ...]] = {
    "H8O_p0_val_guard": ("omnigen2",),
    "H8O_p0_mech_oracle": ("omnigen2",),
    "H8Q_p0_mech_oracle": ("qwen",),
    "H8Q_p0_sparse_stride": ("qwen",),
    **{sid: ("qwen", "qwen_lightning_lora") for sid in ALL_V2_6_SHARDS},
    "H10A_Q_a": ("qwen",),
    "H10A_Q_b": ("qwen",),
    "H10A_QL_a": ("qwen", "qwen_lightning_lora"),
    "H10A_QL_b": ("qwen", "qwen_lightning_lora"),
    "H10A_O_a": ("omnigen2",),
    "H10A_O_b": ("omnigen2",),
    "H10A_F": ("flux2",),
    "H11_smoke": ("qwen", "qwen_lightning_lora", "omnigen2", "flux2"),
    "H11Q_cal_scan": ("qwen",),
    "H11O_cal_scan": ("omnigen2",),
    "H11QL_cal_scan": ("qwen", "qwen_lightning_lora"),
    "H11F_cal_scan": ("flux2",),
    "H11Q_val_gate": ("qwen",),
    "H11O_val_gate": ("omnigen2",),
    "H11QL_val_gate": ("qwen", "qwen_lightning_lora"),
    "H11F_val_gate": ("flux2",),
    "H11Q_f36_a": ("qwen",),
    "H11Q_f36_b": ("qwen",),
    "H11O_f36_a": ("omnigen2",),
    "H11O_f36_b": ("omnigen2",),
    "H11QL_f36_a": ("qwen", "qwen_lightning_lora"),
    "H11QL_f36_b": ("qwen", "qwen_lightning_lora"),
    "H11F_f36": ("flux2",),
    "H12_smoke": ("qwen", "flux2"),
    "H12Q_refadapt_cal": ("qwen",),
    "H12QL_refadapt_cal": ("qwen", "qwen_lightning_lora"),
    "H12F_topi_cal": ("flux2",),
    "H12Q_topi_cal": ("qwen",),
    "H12QL_topi_cal": ("qwen", "qwen_lightning_lora"),
    "H12Q_cacheedit_cal": ("qwen",),
    "H12Q_refadapt_val": ("qwen",),
    "H12Q_refadapt_f36_a": ("qwen",),
    "H12Q_refadapt_f36_b": ("qwen",),
    "H12QL_refadapt_eval": ("qwen", "qwen_lightning_lora"),
    "H12F_topi_eval": ("flux2",),
    "H12Q_topi_val": ("qwen",),
    "H12Q_topi_f36_a": ("qwen",),
    "H12Q_topi_f36_b": ("qwen",),
    "H12QL_topi_eval": ("qwen", "qwen_lightning_lora"),
    "H12Q_cacheedit_val": ("qwen",),
    "H12Q_cacheedit_f36_a": ("qwen",),
    "H12Q_cacheedit_f36_b": ("qwen",),
    "H12Q21_native_kv": ("qwen21",),
}

STAGE2_LPT_WEIGHT: dict[str, int] = {
    "H6O_f36_a": 100,
    "H6O_f36_b": 100,
    "H7O_ablation": 95,
    "H7Q_ablation": 90,
    "H6Q_f36_ortho_a": 85,
    "H6Q_f36_ortho_b": 85,
    "H3FQ_a": 80,
    "H3FQ_b": 80,
    "H4BQ_f36_a": 80,
    "H4BQ_f36_b": 80,
    "H8Q_p0_mech_oracle": 78,
    "H10A_Q_a": 76,
    "H10A_Q_b": 76,
    "H11Q_f36_a": 76,
    "H11Q_f36_b": 76,
    "H6O_val": 75,
    "H7O_lifecycle": 70,
    "H8O_p0_mech_oracle": 68,
    "H10A_O_a": 66,
    "H10A_O_b": 66,
    "H11O_f36_a": 66,
    "H11O_f36_b": 66,
    "H2Q": 65,
    "H8O_p0_val_guard": 62,
    "H6Q_scale_all": 60,
    "H6O_scale": 60,
    "H9QL_f36_a": 60,
    "H9QL_f36_b": 60,
    "H11Q_val_gate": 60,
    "H8Q_p0_sparse_stride": 58,
    "H1Q": 55,
    "H4BQ_val": 55,
    "H11O_val_gate": 54,
    "H9QL_mech_oracle": 52,
    "H5Q_probe": 50,
    "H10A_QL_a": 48,
    "H10A_QL_b": 48,
    "H11QL_f36_a": 48,
    "H11QL_f36_b": 48,
    "H4DQ": 45,
    "H6O_pub": 45,
    "H9QL_val": 45,
    "H11QL_val_gate": 42,
    "H9QL_scale": 40,
    "H9QL_pub": 35,
    "H7O_audit": 35,
    "H3S": 30,
    "H3FF": 25,
    "H4BF": 25,
    "H10A_F": 22,
    "H11F_f36": 22,
    "H11F_val_gate": 20,
    "H6F_ortho": 20,
    "H6F_scale_all": 20,
    "H7F_ablation": 20,
    "H2F": 15,
    "H1F": 15,
    "H4DF": 15,
    "H12Q_cacheedit_f36_a": 92,
    "H12Q_cacheedit_f36_b": 92,
    "H12Q_refadapt_f36_a": 84,
    "H12Q_refadapt_f36_b": 84,
    "H12Q_topi_f36_a": 84,
    "H12Q_topi_f36_b": 84,
    "H12Q_cacheedit_val": 64,
    "H12Q_refadapt_val": 60,
    "H12Q_topi_val": 60,
    "H12QL_refadapt_eval": 56,
    "H12QL_topi_eval": 56,
    "H12Q21_native_kv": 48,
    "H12F_topi_eval": 32,
}


def _parse_h11_models_arg(raw: str) -> tuple[str, ...]:
    from .h11_expanded_scan import parse_h11_models

    return parse_h11_models(raw)


def _parse_h12_methods_arg(raw: str) -> tuple[str, ...]:
    from .h12_multiref_baselines import parse_h12_methods

    return parse_h12_methods(raw)


def _parse_h12_models_arg(raw: str) -> tuple[str, ...]:
    from .h12_multiref_baselines import parse_h12_models

    return parse_h12_models(raw)


def _filter_h12_shards(
    shards: list[str],
    h12_methods: tuple[str, ...],
    h12_models: tuple[str, ...],
) -> list[str]:
    method_set = set(h12_methods)
    model_set = set(h12_models)
    out: list[str] = []
    for sid in shards:
        if not sid.startswith("H12"):
            out.append(sid)
            continue
        if sid == "H12_smoke":
            if method_set and model_set:
                out.append(sid)
            continue
        if sid.startswith("H12Q21"):
            m_model, m_method = "qwen21", "qwen21"
        else:
            if sid.startswith("H12QL_"):
                m_model = "qwen_lightning8"
            elif sid.startswith("H12Q_"):
                m_model = "qwen"
            elif sid.startswith("H12F_"):
                m_model = "flux2"
            else:
                out.append(sid)
                continue
            if "refadapt" in sid:
                m_method = "refadapt"
            elif "topi" in sid:
                m_method = "topi"
            elif "cacheedit" in sid:
                m_method = "cacheedit"
            else:
                out.append(sid)
                continue
        if m_model in model_set and m_method in method_set:
            out.append(sid)
    return out


def _filter_h11_shards_by_models(shards: list[str], h11_models: tuple[str, ...]) -> list[str]:
    model_set = set(h11_models)
    out: list[str] = []
    for sid in shards:
        if sid == "H11_smoke":
            if model_set:
                out.append(sid)
        elif sid.startswith("H11Q_"):
            if "qwen" in model_set:
                out.append(sid)
        elif sid.startswith("H11O_"):
            if "omnigen2" in model_set:
                out.append(sid)
        elif sid.startswith("H11QL_"):
            if "qwen_lightning8" in model_set:
                out.append(sid)
        elif sid.startswith("H11F_"):
            if "flux2" in model_set:
                out.append(sid)
        else:
            out.append(sid)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase-2 (v2 / v2.1 / Plan A / H11 / H12) multi-ref multi-round benchmark suite")
    parser.add_argument("--suite", choices=("v2", "expanded_scan", "h12_baselines"), default="v2")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--gpus", default="auto", help="Comma/space-separated GPU indices/UUIDs or 'auto'")
    parser.add_argument("--gpu", default=None, help="Single physical GPU index/UUID override")
    parser.add_argument(
        "--shards",
        nargs="+",
        default=None,
        choices=(
            list(ALL_V2_SHARDS)
            + list(ALL_V2_1_SHARDS)
            + list(V2_2_PROBE_SHARDS)
            + list(ALL_V2_3_SHARDS)
            + list(V2_4_SUPP_SHARDS)
            + list(V2_5_P0_GATE_SHARDS)
            + list(ALL_V2_6_SHARDS)
            + list(V2_7_AGING_MAIN_SHARDS)
            + list(ALL_V2_8_SHARDS)
            + list(ALL_V2_9_SHARDS)
        ),
    )
    parser.add_argument("--h11-blocks", type=str, default="A,B,C,D", help="Comma-separated H11 scan blocks (A,B,C,D)")
    parser.add_argument(
        "--h11-models",
        type=str,
        default="qwen,omnigen2,qwen_lightning8,flux2",
        help="Comma-separated H11 target models (qwen,omnigen2,qwen_lightning8,flux2)",
    )
    parser.add_argument(
        "--resolution-mode",
        choices=("native", "512", "1024"),
        default=None,
        help="Image resolution mode (defaults to 'native' for h12_baselines, '512' otherwise)",
    )
    parser.add_argument("--qwen21-model", type=str, default=None, help="Optional offline Qwen-Image-2.1 directory")
    parser.add_argument("--qwen21-python", type=str, default=None, help="Optional Python binary for H12Q21* shards")
    parser.add_argument("--omnicontext-dir", type=str, default=None, help="Optional offline OmniContext Arrow directory")
    parser.add_argument("--skip-qwen21", action="store_true")
    parser.add_argument(
        "--h12-methods",
        type=str,
        default="refadapt,topi,cacheedit,qwen21",
        help="Comma-separated H12 methods (refadapt,topi,cacheedit,qwen21)",
    )
    parser.add_argument(
        "--h12-models",
        type=str,
        default="qwen,qwen_lightning8,flux2,qwen21",
        help="Comma-separated H12 models (qwen,qwen_lightning8,flux2,qwen21)",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--qwen-model", type=str, default=None)
    parser.add_argument("--qwen-lightning-lora", type=str, default=None)
    parser.add_argument("--flux2-model", type=str, default=None)
    parser.add_argument("--omnigen2-model", type=str, default=None)
    parser.add_argument("--clip-model", type=str, default=None)
    parser.add_argument("--vlm-judge-model", type=str, default=None)
    parser.add_argument("--v2-run-dir", type=Path, default=None, help="Optional completed v2 run dir to reuse Cal12 thresholds")
    parser.add_argument("--magicbrush-dir", type=str, default=None, help="Optional offline MagicBrush dataset dir for H4D")
    parser.add_argument("--imgedit-dir", type=str, default=None, help="Optional offline ImgEdit-Bench dataset dir for H4D")
    parser.add_argument("--enable-vlm-judge", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--skip-qwen-lightning", action="store_true")
    parser.add_argument("--skip-flux2", action="store_true")
    parser.add_argument("--skip-omnigen2", action="store_true")
    parser.add_argument("--force-shards", nargs="*", default=[])
    parser.add_argument("--max-used-mib", type=int, default=1024)
    return parser.parse_args(argv)


def _load_v2_summarizer():
    spec = importlib.util.spec_from_file_location("summarize_h20_v2", REPO_ROOT / "scripts" / "summarize_h20_v2.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tail_file(path: Path, n_lines: int = 20) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def _run_stage(
    stage_name: str,
    stage_shards: list[str],
    *,
    run_dir: Path,
    logs_dir: Path,
    idle_gpus: list[int],
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], bool]:
    if not stage_shards:
        return {}, False
    print(f"\n=== [{stage_name}] Launching {len(stage_shards)} shard(s): {stage_shards} ===", flush=True)
    queue = deque(stage_shards)
    queue_lock = threading.Lock()
    stage_results: dict[str, dict[str, Any]] = {}

    def _worker(gpu_idx: int) -> None:
        while True:
            with queue_lock:
                if not queue:
                    return
                sid = queue.popleft()
            shard_dir = run_dir / sid
            shard_dir.mkdir(parents=True, exist_ok=True)
            clear_stale_shard_markers(shard_dir)
            cfg_path = shard_dir / "shard_config.json"
            _, defaults = SHARD_SPECS[sid]
            cfg_obj = {
                **defaults,
                "shard": sid,
                "shard_id": sid,
                "mode": args.mode,
                "gpu_idx": gpu_idx,
                "out_dir": str(shard_dir),
                "results_root": str(run_dir),
                "qwen_model": args.qwen_model,
                "qwen_lightning_lora": args.qwen_lightning_lora,
                "flux2_model": args.flux2_model,
                "omnigen2_model": args.omnigen2_model,
                "clip_model": args.clip_model,
                "vlm_judge_model": args.vlm_judge_model,
                "v2_run_dir": str(args.v2_run_dir) if args.v2_run_dir is not None else None,
                "magicbrush_dir": args.magicbrush_dir,
                "imgedit_dir": args.imgedit_dir,
                "enable_vlm_judge": bool(args.enable_vlm_judge),
                "skip_qwen": bool(args.skip_qwen),
                "skip_qwen_lightning": bool(args.skip_qwen_lightning),
                "skip_flux2": bool(args.skip_flux2),
                "skip_omnigen2": bool(args.skip_omnigen2),
                "skip_qwen21": bool(getattr(args, "skip_qwen21", False)),
                "resolution_mode": str(args.resolution_mode or ("native" if args.suite == "h12_baselines" else "512")),
                "qwen21_model": args.qwen21_model,
                "omnicontext_dir": args.omnicontext_dir,
                "h11_blocks": str(args.h11_blocks),
                "h11_models": list(_parse_h11_models_arg(args.h11_models)),
                "h12_methods": list(_parse_h12_methods_arg(args.h12_methods)),
                "h12_models": list(_parse_h12_models_arg(args.h12_models)),
            }
            cfg_path.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            log_path = logs_dir / f"{sid}.log"

            env = dict(os.environ)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_DATASETS_OFFLINE"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["MULTIH20_MAX_USED_MIB"] = str(args.max_used_mib)
            env["PYTHONPATH"] = str(REPO_ROOT) + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

            worker_py = (
                str(args.qwen21_python)
                if (sid.startswith("H12Q21") and getattr(args, "qwen21_python", None))
                else sys.executable
            )
            print(f"[START {sid} ({stage_name}) @ GPU {gpu_idx}] -> {log_path}", flush=True)
            t_s0 = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    [worker_py, "-u", "-m", "h20_suite._worker_v2", "--shard", sid, "--cfg", str(cfg_path)],
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            wall_s = time.perf_counter() - t_s0
            res_json = shard_dir / "result.json"
            st_lbl = "failed"
            if proc.returncode == 0 and res_json.is_file():
                try:
                    st_lbl = json.loads(res_json.read_text(encoding="utf-8")).get("status", "ok")
                except Exception:
                    st_lbl = "ok"
            stage_results[sid] = {
                "shard": sid,
                "stage": stage_name,
                "gpu_idx": gpu_idx,
                "returncode": proc.returncode,
                "status": st_lbl,
                "wall_s": round(wall_s, 1),
                "log_path": str(log_path),
            }
            print(f"[DONE  {sid} ({stage_name}) @ GPU {gpu_idx}] status={st_lbl} wall={wall_s:.1f}s rc={proc.returncode}", flush=True)
            if proc.returncode != 0:
                print(f"--- Tail of {log_path} ---\n{_tail_file(log_path, 20)}\n---", file=sys.stderr, flush=True)
            with queue_lock:
                has_more = bool(queue)
            if has_more:
                try:
                    wait_gpu_idle(gpu_idx, max_used_mib=args.max_used_mib, timeout_s=15.0, poll_interval_s=1.0)
                except Exception:
                    pass

    active_gpus = list(dict.fromkeys(idle_gpus))[: len(stage_shards)]
    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        for f in [pool.submit(_worker, g) for g in active_gpus]:
            f.result()

    any_failed = any(v["returncode"] != 0 for v in stage_results.values())
    return stage_results, any_failed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all0 = time.perf_counter()

    if args.resolution_mode is None:
        args.resolution_mode = "native" if args.suite == "h12_baselines" else "512"

    h11_models = _parse_h11_models_arg(args.h11_models)
    h12_methods = _parse_h12_methods_arg(args.h12_methods)
    h12_models = _parse_h12_models_arg(args.h12_models)
    if args.shards is None:
        if args.suite == "h12_baselines":
            raw_shards = list(ALL_V2_9_SHARDS)
        elif args.suite == "expanded_scan":
            raw_shards = list(ALL_V2_8_SHARDS)
        else:
            raw_shards = list(ALL_V2_SHARDS)
    else:
        raw_shards = list(args.shards)
    args.shards = _filter_h12_shards(
        _filter_h11_shards_by_models(raw_shards, h11_models),
        h12_methods,
        h12_models,
    )

    env_info = discover_environment(
        qwen_override=args.qwen_model,
        qwen_lightning_lora_override=args.qwen_lightning_lora,
        qwen21_override=args.qwen21_model,
        flux2_override=args.flux2_model,
        omnigen2_override=args.omnigen2_model,
        clip_override=args.clip_model,
        vlm_judge_override=args.vlm_judge_model,
        magicbrush_override=args.magicbrush_dir,
        imgedit_override=args.imgedit_dir,
        omnicontext_override=args.omnicontext_dir,
        out_override=args.out_dir,
    )
    need_ql = (
        any(
            s in ALL_V2_6_SHARDS
            or s in ("H10A_QL_a", "H10A_QL_b", "H11QL_cal_scan", "H11QL_val_gate", "H11QL_f36_a", "H11QL_f36_b")
            or s in ("H12QL_refadapt_cal", "H12QL_refadapt_eval", "H12QL_topi_cal", "H12QL_topi_eval")
            or (s == "H11_smoke" and "qwen_lightning8" in h11_models)
            or (s == "H12_smoke" and "qwen_lightning8" in h12_models)
            for s in args.shards
        )
        and not bool(getattr(args, "skip_qwen_lightning", False))
    )
    asset_info = verify_v2_assets(
        qwen_lightning_lora_override=args.qwen_lightning_lora,
        qwen_model_override=args.qwen_model,
        validate_qwen_lightning=need_ql,
    )
    native_asset_info = verify_native_assets()

    gpu_req = args.gpu if args.gpu is not None else args.gpus
    gpu_inv = list_gpus()
    idle_gpus = select_idle_gpus(gpu_req, max_used_mib=args.max_used_mib, gpus_inventory=gpu_inv, check_lock=True)

    if args.resume is not None:
        run_dir = args.resume.expanduser().resolve()
    elif args.out_dir is not None:
        run_dir = args.out_dir.expanduser().resolve()
    else:
        stamp = utc_now().replace(":", "").replace("-", "").split(".")[0] + "Z"
        prefix = (
            "h20-h12"
            if args.suite == "h12_baselines"
            else ("h20-h11" if args.suite == "expanded_scan" else "h20-v2")
        )
        run_dir = default_results_root() / f"{prefix}-{args.mode}-{stamp}-{uuid4().hex[:6]}"

    req_set = list(dict.fromkeys(args.shards))
    smoke_all = [s for s in (*V2_8_EXPANDED_SCAN_SMOKE_SHARDS, *V2_9_H12_SMOKE_SHARDS) if s in req_set]
    s1_all = [
        s
        for s in (
            *STAGE1_SHARDS,
            *V2_1_STAGE1_SHARDS,
            *V2_3_STAGE1_SHARDS,
            *V2_6_QWEN_LIGHTNING8_STAGE1_SHARDS,
            *V2_8_EXPANDED_SCAN_STAGE1_SHARDS,
            *V2_9_H12_STAGE1_SHARDS,
        )
        if s in req_set
    ]
    s2_raw = [
        s
        for s in (
            *STAGE2_SHARDS,
            *V2_1_STAGE2_SHARDS,
            *V2_2_PROBE_SHARDS,
            *V2_3_STAGE2_SHARDS,
            *V2_4_SUPP_SHARDS,
            *V2_5_P0_GATE_SHARDS,
            *V2_6_QWEN_LIGHTNING8_STAGE2_SHARDS,
            *V2_7_AGING_MAIN_SHARDS,
            *V2_8_EXPANDED_SCAN_STAGE2_SHARDS,
            *V2_9_H12_STAGE2_SHARDS,
        )
        if s in req_set
    ]
    s2_all = [sid for _, sid in sorted(enumerate(s2_raw), key=lambda p: (-STAGE2_LPT_WEIGHT.get(p[1], 10), p[0]))]
    s3_raw = [s for s in V2_8_EXPANDED_SCAN_STAGE3_SHARDS if s in req_set]
    s3_all = [sid for _, sid in sorted(enumerate(s3_raw), key=lambda p: (-STAGE2_LPT_WEIGHT.get(p[1], 10), p[0]))]

    resume_reasons: dict[str, str] = {}

    def _filter_resume(sids: list[str]) -> tuple[list[str], list[str]]:
        todo, skipped = [], []
        force_set = set(args.force_shards or [])
        for sid in sids:
            if args.resume is not None:
                if sid in force_set:
                    resume_reasons[sid] = "forced_rerun"
                    todo.append(sid)
                    continue
                done, reason = is_completed_shard_result(run_dir, sid, expected_mode=args.mode)
                resume_reasons[sid] = reason
                if done:
                    skipped.append(sid)
                    continue
            todo.append(sid)
        return todo, skipped

    smoke_todo, smoke_skip = _filter_resume(smoke_all)
    s1_todo, s1_skip = _filter_resume(s1_all)
    s2_todo, s2_skip = _filter_resume(s2_all)
    s3_todo, s3_skip = _filter_resume(s3_all)

    plan = {
        "suite": args.suite,
        "host": os.uname().nodename,
        "started_at": utc_now(),
        "mode": args.mode,
        "resolution_mode": args.resolution_mode,
        "h11_blocks": args.h11_blocks,
        "h11_models": list(h11_models),
        "h12_methods": list(h12_methods),
        "h12_models": list(h12_models),
        "run_dir": str(run_dir),
        "idle_gpus": idle_gpus,
        "gpu_inventory": gpu_inv,
        "smoke_shards": smoke_all,
        "stage1_shards": s1_all,
        "stage2_shards": s2_all,
        "stage3_shards": s3_all,
        "smoke_todo": smoke_todo,
        "stage1_todo": s1_todo,
        "stage2_todo": s2_todo,
        "stage3_todo": s3_todo,
        "skipped_resume": smoke_skip + s1_skip + s2_skip + s3_skip,
        "resume_details": resume_reasons,
        "skip_qwen": bool(args.skip_qwen),
        "skip_qwen_lightning": bool(args.skip_qwen_lightning),
        "skip_flux2": bool(args.skip_flux2),
        "skip_omnigen2": bool(args.skip_omnigen2),
        "skip_qwen21": bool(args.skip_qwen21),
        "qwen_lightning_lora": args.qwen_lightning_lora,
        "omnigen2_model": args.omnigen2_model,
        "qwen21_model": env_info.get("qwen21_model"),
        "qwen21_python": args.qwen21_python,
        "diffusers_qwen21_available": env_info.get("diffusers_qwen21_available"),
        "omnicontext_dataset": env_info.get("omnicontext_dataset"),
        "force_shards": list(args.force_shards or []),
        "enable_vlm_judge": bool(args.enable_vlm_judge),
        "env": env_info,
        "assets": asset_info,
        "native_assets": native_asset_info,
    }

    if args.check_inputs or args.dry_run:
        print(json.dumps(plan, indent=2))
        if not idle_gpus and not args.dry_run:
            print("WARNING: No idle GPUs found matching request.", file=sys.stderr)
        return 0

    if not idle_gpus:
        raise RuntimeError(f"No idle GPUs available (request={gpu_req!r}, inventory={gpu_inv})")

    if args.resume is not None:
        all_skipped = smoke_skip + s1_skip + s2_skip + s3_skip
        all_requeue = {sid: resume_reasons[sid] for sid in (smoke_todo + s1_todo + s2_todo + s3_todo) if sid in resume_reasons}
        print(f"[RESUME] Skipping {len(all_skipped)} completed shard(s): {all_skipped}", flush=True)
        print(f"[RESUME] Re-queuing {len(all_requeue)} shard(s): {all_requeue}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "RUN_PLAN_V2.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    def _summarize() -> dict[str, Any]:
        has_non_h11 = any(s not in ALL_V2_8_SHARDS for s in req_set)
        has_non_h12 = any(s not in ALL_V2_9_SHARDS for s in req_set)
        if args.suite == "h12_baselines" and not has_non_h12:
            from .h12_multiref_baselines import summarize_h12_run_directory

            return summarize_h12_run_directory(run_dir)
        if args.suite == "expanded_scan" and not has_non_h11:
            from .h11_expanded_scan import summarize_h11_run_directory

            return summarize_h11_run_directory(run_dir)
        out_v2 = _load_v2_summarizer().summarize_v2_run_directory(run_dir)
        if any(s in ALL_V2_8_SHARDS for s in req_set):
            from .h11_expanded_scan import summarize_h11_run_directory

            summarize_h11_run_directory(run_dir)
        if any(s in ALL_V2_9_SHARDS for s in req_set):
            from .h12_multiref_baselines import summarize_h12_run_directory

            summarize_h12_run_directory(run_dir)
        return out_v2

    if not smoke_todo and not s1_todo and not s2_todo and not s3_todo:
        print(f"All requested shards already complete in {run_dir}: {smoke_skip + s1_skip + s2_skip + s3_skip}")
        _summarize()
        return 0

    all_status: dict[str, dict[str, Any]] = {}
    cur_gpus = idle_gpus

    def _refresh_gpus(stage_label: str) -> list[int]:
        deadline = time.monotonic() + 15.0
        refreshed = select_idle_gpus(gpu_req, max_used_mib=args.max_used_mib, check_lock=True)
        while not refreshed and time.monotonic() < deadline:
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
            refreshed = select_idle_gpus(gpu_req, max_used_mib=args.max_used_mib, check_lock=True)
        if not refreshed:
            raise RuntimeError(f"No idle GPUs remaining before {stage_label} (request={gpu_req!r})")
        print(f"[{stage_label}] Refreshed idle GPUs: {refreshed}", flush=True)
        return refreshed

    if smoke_todo:
        sm_res, sm_fail = _run_stage("Smoke", smoke_todo, run_dir=run_dir, logs_dir=logs_dir, idle_gpus=cur_gpus, args=args)
        all_status.update(sm_res)
        if sm_fail:
            print("Smoke failed; aborting subsequent stages.", file=sys.stderr, flush=True)
            return 1
        if s1_todo or s2_todo or s3_todo:
            cur_gpus = _refresh_gpus("Stage1")

    if s1_todo:
        s1_res, s1_fail = _run_stage("Stage1", s1_todo, run_dir=run_dir, logs_dir=logs_dir, idle_gpus=cur_gpus, args=args)
        all_status.update(s1_res)
        if s1_fail:
            print("Stage 1 failed; aborting Stage 2/3.", file=sys.stderr, flush=True)
            return 1
        if s2_todo or s3_todo:
            cur_gpus = _refresh_gpus("Stage2")

    s2_fail = False
    if s2_todo:
        s2_res, s2_fail = _run_stage("Stage2", s2_todo, run_dir=run_dir, logs_dir=logs_dir, idle_gpus=cur_gpus, args=args)
        all_status.update(s2_res)
        if s2_fail and s3_todo:
            print("Stage 2 failed; aborting Stage 3.", file=sys.stderr, flush=True)
            return 1
        if s3_todo:
            cur_gpus = _refresh_gpus("Stage3")

    s3_fail = False
    if s3_todo:
        s3_res, s3_fail = _run_stage("Stage3", s3_todo, run_dir=run_dir, logs_dir=logs_dir, idle_gpus=cur_gpus, args=args)
        all_status.update(s3_res)

    sum_out = _summarize()
    total_wall = time.perf_counter() - t_all0
    print(f"\nCompleted {args.suite} suite in {total_wall:.1f}s. Summary written to:\n  {sum_out['summary_md']}\n", flush=True)
    return 1 if (s2_fail or s3_fail) else 0


if __name__ == "__main__":
    raise SystemExit(main())
