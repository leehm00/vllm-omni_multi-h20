# SPDX-License-Identifier: Apache-2.0
"""Subprocess worker entrypoint for one H20 experiment shard."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

SHARD_MODULES = {
    "S0": "h20_suite.s0_kernels_pcie",
    "S1": "h20_suite.s1_qwen_waterfall",
    "S2": "h20_suite.s2_qwen_cross_ladder",
    "S3": "h20_suite.s3_qwen_r5_session",
    "S4": "h20_suite.s4_flux2_p1_r5",
    "S5": "h20_suite.s5_probes_swap_retire",
    "S6": "h20_suite.s6_holdout12_eval",
    "S7": "h20_suite.s7_longterm_roadmap",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single H20 experiment shard")
    parser.add_argument("--shard", required=True, choices=sorted(SHARD_MODULES))
    parser.add_argument("--cfg", required=True, type=Path)
    args = parser.parse_args()

    cfg = json.loads(args.cfg.read_text(encoding="utf-8"))
    mod = importlib.import_module(SHARD_MODULES[args.shard])
    res = mod.run_shard(cfg)
    print(json.dumps({"shard": args.shard, "status": res.get("status"), "wall_seconds": res.get("wall_seconds")}))


if __name__ == "__main__":
    main()
