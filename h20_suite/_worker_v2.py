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
