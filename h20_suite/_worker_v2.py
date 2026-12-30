# SPDX-License-Identifier: Apache-2.0
"""Subprocess worker entrypoint for one Phase-2 (v2) H20 experiment shard."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

SHARD_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "H0": ("h20_suite.h0_audit_int8_online", {}),
    "H1F_cal": ("h20_suite.h1_cal_val_selector", {"model": "flux2", "phase": "cal"}),
    "H1Q_cal": ("h20_suite.h1_cal_val_selector", {"model": "qwen", "phase": "cal"}),
    "H1F": ("h20_suite.h1_cal_val_selector", {"model": "flux2", "phase": "val"}),
    "H1Q": ("h20_suite.h1_cal_val_selector", {"model": "qwen", "phase": "val"}),
    "H2F": ("h20_suite.h2_sessions_ops_pool", {"model": "flux2"}),
    "H2Q": ("h20_suite.h2_sessions_ops_pool", {"model": "qwen"}),
    "H3S": ("h20_suite.h3_system_ortho_finaltest", {"part": "system_ortho"}),
    "H3FF": ("h20_suite.h3_system_ortho_finaltest", {"part": "final36", "model": "flux2", "case_slice": [0, 36]}),
    "H3FQ_a": ("h20_suite.h3_system_ortho_finaltest", {"part": "final36", "model": "qwen", "case_slice": [0, 18]}),
    "H3FQ_b": ("h20_suite.h3_system_ortho_finaltest", {"part": "final36", "model": "qwen", "case_slice": [18, 36]}),
    # v2.1 Strictly Naive External Baselines (H4B) + Optional Public Multi-Turn Datasets (H4D)
    "H4B_cal_F": ("h20_suite.h4_naive_baselines", {"model": "flux2", "phase": "cal"}),
    "H4B_cal_Q": ("h20_suite.h4_naive_baselines", {"model": "qwen", "phase": "cal"}),
    "H4BF": ("h20_suite.h4_naive_baselines", {"model": "flux2", "phase": "eval_flux2"}),
    "H4BQ_val": ("h20_suite.h4_naive_baselines", {"model": "qwen", "phase": "eval_qwen_val"}),
    "H4BQ_f36_a": ("h20_suite.h4_naive_baselines", {"model": "qwen", "phase": "eval_qwen_final36", "case_slice": [0, 18]}),
    "H4BQ_f36_b": ("h20_suite.h4_naive_baselines", {"model": "qwen", "phase": "eval_qwen_final36", "case_slice": [18, 36]}),
    "H4DF": ("h20_suite.h4_public_datasets", {"model": "flux2"}),
    "H4DQ": ("h20_suite.h4_public_datasets", {"model": "qwen"}),
    # Plan A P2 Orthogonal Composition & K/Resolution Scaling Probes (H5)
    "H5Q_probe": ("h20_suite.h5_ortho_scaling_probe", {"model": "qwen", "phase": "ortho_probe"}),
    "H5Q_scale": ("h20_suite.h5_ortho_scaling_probe", {"model": "qwen", "phase": "k_scale"}),
    "H5F_scale": ("h20_suite.h5_ortho_scaling_probe", {"model": "flux2", "phase": "k_scale"}),
    # v2.3 Dense Matrix Closure (H6)
    "H6O_cal": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "cal"}),
    "H6Q_cal_ortho": ("h20_suite.h6_matrix_closure", {"model": "qwen", "phase": "cal_ortho"}),
    "H6Q_f36_ortho_a": ("h20_suite.h6_matrix_closure", {"model": "qwen", "phase": "f36_ortho", "case_slice": [0, 18]}),
    "H6Q_f36_ortho_b": ("h20_suite.h6_matrix_closure", {"model": "qwen", "phase": "f36_ortho", "case_slice": [18, 36]}),
    "H6F_ortho": ("h20_suite.h6_matrix_closure", {"model": "flux2", "phase": "ortho"}),
    "H6Q_scale_all": ("h20_suite.h6_matrix_closure", {"model": "qwen", "phase": "scale_all"}),
    "H6F_scale_all": ("h20_suite.h6_matrix_closure", {"model": "flux2", "phase": "scale_all"}),
    "H6O_val": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "val"}),
    "H6O_f36_a": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "f36", "case_slice": [0, 18]}),
    "H6O_f36_b": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "f36", "case_slice": [18, 36]}),
    "H6O_pub": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "pub"}),
    "H6O_scale": ("h20_suite.h6_matrix_closure", {"model": "omnigen2", "phase": "scale"}),
    # v2.4 Comprehensive Supplementary Experiments (H7)
    "H7O_audit": ("h20_suite.h7_supplementary_ablations", {"model": "omnigen2", "phase": "audit"}),
    "H7O_lifecycle": ("h20_suite.h7_supplementary_ablations", {"model": "omnigen2", "phase": "lifecycle"}),
    "H7Q_ablation": ("h20_suite.h7_supplementary_ablations", {"model": "qwen", "phase": "ablation"}),
    "H7F_ablation": ("h20_suite.h7_supplementary_ablations", {"model": "flux2", "phase": "ablation"}),
    "H7O_ablation": ("h20_suite.h7_supplementary_ablations", {"model": "omnigen2", "phase": "ablation"}),
    # v2.5 P0 Gate Shards (Cal12 / Val12 only, zero Final36 leakage)
    "H8O_p0_val_guard": ("h20_suite.h8_p0_gates", {"model": "omnigen2", "phase": "p0_val_guard"}),
    "H8O_p0_mech_oracle": ("h20_suite.h8_p0_gates", {"model": "omnigen2", "phase": "p0_mech_oracle"}),
    "H8Q_p0_mech_oracle": ("h20_suite.h8_p0_gates", {"model": "qwen", "phase": "p0_mech_oracle"}),
    "H8Q_p0_sparse_stride": ("h20_suite.h8_p0_gates", {"model": "qwen", "phase": "p0_sparse_stride"}),
    # v2.6 Qwen-Image-Edit-2509-Lightning-8Step Full Matrix (H9QL)
    "H9QL_cal": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "cal"}),
    "H9QL_val": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "val"}),
    "H9QL_f36_a": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "f36", "case_slice": [0, 18]}),
    "H9QL_f36_b": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "f36", "case_slice": [18, 36]}),
    "H9QL_pub": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "pub"}),
    "H9QL_scale": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "scale"}),
    "H9QL_mech_oracle": ("h20_suite.h9_qwen_lightning8", {"model": "qwen_lightning8", "phase": "mech_oracle"}),
    # v2.7 Online-PerRef-Aging Main-Table Backfill (H10A)
    "H10A_Q_a": ("h20_suite.h10_aging_main", {"model": "qwen", "f36_slice": [0, 18], "val_slice": [0, 6], "run_r5": True}),
    "H10A_Q_b": ("h20_suite.h10_aging_main", {"model": "qwen", "f36_slice": [18, 36], "val_slice": [6, 12], "run_r5": False}),
    "H10A_QL_a": ("h20_suite.h10_aging_main", {"model": "qwen_lightning8", "f36_slice": [0, 18], "val_slice": [0, 6], "run_r5": True}),
    "H10A_QL_b": ("h20_suite.h10_aging_main", {"model": "qwen_lightning8", "f36_slice": [18, 36], "val_slice": [6, 12], "run_r5": False}),
    "H10A_O_a": ("h20_suite.h10_aging_main", {"model": "omnigen2", "f36_slice": [0, 18], "val_slice": [0, 6], "run_r5": True}),
    "H10A_O_b": ("h20_suite.h10_aging_main", {"model": "omnigen2", "f36_slice": [18, 36], "val_slice": [6, 12], "run_r5": False}),
    "H10A_F": ("h20_suite.h10_aging_main", {"model": "flux2", "f36_slice": [0, 36], "val_slice": [0, 12], "run_r5": True}),
    # v2.8 Expanded Condition & Noisy Scan Suite (H11)
    "H11_smoke": ("h20_suite.h11_expanded_scan", {"phase": "smoke"}),
    "H11Q_cal_scan": ("h20_suite.h11_expanded_scan", {"model": "qwen", "phase": "cal_scan"}),
    "H11O_cal_scan": ("h20_suite.h11_expanded_scan", {"model": "omnigen2", "phase": "cal_scan"}),
    "H11QL_cal_scan": ("h20_suite.h11_expanded_scan", {"model": "qwen_lightning8", "phase": "cal_scan"}),
    "H11F_cal_scan": ("h20_suite.h11_expanded_scan", {"model": "flux2", "phase": "cal_scan"}),
    "H11Q_val_gate": ("h20_suite.h11_expanded_scan", {"model": "qwen", "phase": "val_gate"}),
    "H11O_val_gate": ("h20_suite.h11_expanded_scan", {"model": "omnigen2", "phase": "val_gate"}),
    "H11QL_val_gate": ("h20_suite.h11_expanded_scan", {"model": "qwen_lightning8", "phase": "val_gate"}),
    "H11F_val_gate": ("h20_suite.h11_expanded_scan", {"model": "flux2", "phase": "val_gate"}),
    "H11Q_f36_a": ("h20_suite.h11_expanded_scan", {"model": "qwen", "phase": "final36", "case_slice": [0, 18], "run_extras": True}),
    "H11Q_f36_b": ("h20_suite.h11_expanded_scan", {"model": "qwen", "phase": "final36", "case_slice": [18, 36], "run_extras": False}),
    "H11O_f36_a": ("h20_suite.h11_expanded_scan", {"model": "omnigen2", "phase": "final36", "case_slice": [0, 18], "run_extras": True}),
    "H11O_f36_b": ("h20_suite.h11_expanded_scan", {"model": "omnigen2", "phase": "final36", "case_slice": [18, 36], "run_extras": False}),
    "H11QL_f36_a": ("h20_suite.h11_expanded_scan", {"model": "qwen_lightning8", "phase": "final36", "case_slice": [0, 18], "run_extras": True}),
    "H11QL_f36_b": ("h20_suite.h11_expanded_scan", {"model": "qwen_lightning8", "phase": "final36", "case_slice": [18, 36], "run_extras": False}),
    "H11F_f36": ("h20_suite.h11_expanded_scan", {"model": "flux2", "phase": "final36", "case_slice": [0, 36], "run_extras": True}),
    # v2.9 External Multi-Ref Baselines & Native-Resolution Suite (H12)
    "H12_smoke": ("h20_suite.h12_multiref_baselines", {"phase": "smoke"}),
    "H12Q_refadapt_cal": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "refadapt", "phase": "cal"}),
    "H12QL_refadapt_cal": ("h20_suite.h12_multiref_baselines", {"model": "qwen_lightning8", "method": "refadapt", "phase": "cal"}),
    "H12F_topi_cal": ("h20_suite.h12_multiref_baselines", {"model": "flux2", "method": "topi", "phase": "cal"}),
    "H12Q_topi_cal": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "topi", "phase": "cal"}),
    "H12QL_topi_cal": ("h20_suite.h12_multiref_baselines", {"model": "qwen_lightning8", "method": "topi", "phase": "cal"}),
    "H12Q_cacheedit_cal": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "cacheedit", "phase": "cal"}),
    "H12Q_refadapt_val": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "refadapt", "phase": "val"}),
    "H12Q_refadapt_f36_a": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "refadapt", "phase": "f36", "case_slice": [0, 18]}),
    "H12Q_refadapt_f36_b": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "refadapt", "phase": "f36", "case_slice": [18, 36]}),
    "H12QL_refadapt_eval": ("h20_suite.h12_multiref_baselines", {"model": "qwen_lightning8", "method": "refadapt", "phase": "eval"}),
    "H12F_topi_eval": ("h20_suite.h12_multiref_baselines", {"model": "flux2", "method": "topi", "phase": "eval"}),
    "H12Q_topi_val": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "topi", "phase": "val"}),
    "H12Q_topi_f36_a": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "topi", "phase": "f36", "case_slice": [0, 18]}),
    "H12Q_topi_f36_b": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "topi", "phase": "f36", "case_slice": [18, 36]}),
    "H12QL_topi_eval": ("h20_suite.h12_multiref_baselines", {"model": "qwen_lightning8", "method": "topi", "phase": "eval"}),
    "H12Q_cacheedit_val": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "cacheedit", "phase": "val"}),
    "H12Q_cacheedit_f36_a": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "cacheedit", "phase": "f36", "case_slice": [0, 18]}),
    "H12Q_cacheedit_f36_b": ("h20_suite.h12_multiref_baselines", {"model": "qwen", "method": "cacheedit", "phase": "f36", "case_slice": [18, 36]}),
    "H12Q21_native_kv": ("h20_suite.h12_multiref_baselines", {"model": "qwen21", "method": "qwen21", "phase": "eval"}),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single Phase-2 (v2) H20 experiment shard")
    parser.add_argument("--shard", required=True, choices=sorted(SHARD_SPECS))
    parser.add_argument("--cfg", required=True, type=Path)
    args = parser.parse_args()

    mod_name, defaults = SHARD_SPECS[args.shard]
    cfg = {**defaults, **json.loads(args.cfg.read_text(encoding="utf-8"))}
    cfg.setdefault("shard_id", args.shard)
    mod = importlib.import_module(mod_name)
    res = mod.run_shard(cfg)
    print(json.dumps({"shard": args.shard, "status": res.get("status"), "wall_seconds": res.get("wall_seconds")}))


if __name__ == "__main__":
    main()
