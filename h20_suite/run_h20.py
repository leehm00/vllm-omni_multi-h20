# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU / single-GPU CLI orchestrator and preflight validator for H20 multi-reference multi-round tests."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

from .common import clear_stale_shard_markers, is_completed_shard_result
from .env_paths import REPO_ROOT, default_results_root, discover_environment, list_gpus, select_idle_gpus, utc_now, verify_assets, wait_gpu_idle

LONGEST_FIRST_ORDER = ("S2", "S6", "S7", "S3", "S5", "S4", "S1", "S0")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified H20 S0-S7 multi-ref multi-round benchmark suite")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--gpus", default="auto", help="Comma/space-separated GPU indices/UUIDs or 'auto'")
    parser.add_argument("--gpu", default=None, help="Single physical GPU index/UUID override")
    parser.add_argument("--shards", nargs="+", default=list(LONGEST_FIRST_ORDER), choices=list(LONGEST_FIRST_ORDER))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--qwen-model", type=str, default=None)
    parser.add_argument("--flux2-model", type=str, default=None)
    parser.add_argument("--clip-model", type=str, default=None)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--skip-flux2", action="store_true")
    parser.add_argument("--max-used-mib", type=int, default=1024)
    return parser.parse_args(argv)


def _load_summarizer():
    spec = importlib.util.spec_from_file_location("summarize_h20_run", REPO_ROOT / "scripts" / "summarize_h20_run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tail_file(path: Path, n_lines: int = 20) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=args.qwen_model,
        flux2_override=args.flux2_model,
        clip_override=args.clip_model,
        out_override=args.out_dir,
    )
    asset_info = verify_assets()

    gpu_req = args.gpu if args.gpu is not None else args.gpus
    gpu_inv = list_gpus()
    idle_gpus = select_idle_gpus(gpu_req, max_used_mib=args.max_used_mib, gpus_inventory=gpu_inv, check_lock=True)

    if args.resume is not None:
        run_dir = args.resume.expanduser().resolve()
    elif args.out_dir is not None:
        run_dir = args.out_dir.expanduser().resolve()
    else:
        stamp = utc_now().replace(":", "").replace("-", "").split(".")[0] + "Z"
        run_dir = default_results_root() / f"h20-multiref-{args.mode}-{stamp}-{uuid4().hex[:6]}"

    requested_set = list(dict.fromkeys(args.shards))
    ordered_shards = [s for s in LONGEST_FIRST_ORDER if s in requested_set]

    todo_shards: list[str] = []
    skipped_resume: list[str] = []
    resume_reasons: dict[str, str] = {}
    for sid in ordered_shards:
        if args.resume is not None:
            done, reason = is_completed_shard_result(run_dir, sid, expected_mode=args.mode)
            resume_reasons[sid] = reason
            if done:
                skipped_resume.append(sid)
                continue
        todo_shards.append(sid)

    plan = {
        "host": os.uname().nodename,
        "started_at": utc_now(),
        "mode": args.mode,
        "run_dir": str(run_dir),
        "idle_gpus": idle_gpus,
        "gpu_inventory": gpu_inv,
        "ordered_shards": ordered_shards,
        "todo_shards": todo_shards,
        "skipped_resume": skipped_resume,
        "resume_details": resume_reasons,
        "env": env_info,
        "assets": asset_info,
    }

    if args.check_inputs or args.dry_run:
        print(json.dumps(plan, indent=2))
        if not idle_gpus and not args.dry_run:
            print("WARNING: No idle GPUs found matching request.", file=sys.stderr)
        return 0

    if not idle_gpus:
        raise RuntimeError(f"No idle GPUs available (request={gpu_req!r}, inventory={gpu_inv})")

    if args.resume is not None:
        requeue_map = {sid: resume_reasons[sid] for sid in todo_shards if sid in resume_reasons}
        print(f"[RESUME] Skipping {len(skipped_resume)} completed shard(s): {skipped_resume}", flush=True)
        print(f"[RESUME] Re-queuing {len(requeue_map)} shard(s): {requeue_map}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "RUN_PLAN.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    if not todo_shards:
        print(f"All requested shards already complete in {run_dir}: {skipped_resume}")
        _load_summarizer().summarize_run_directory(run_dir)
        return 0

    queue = deque(todo_shards)
    queue_lock = __import__("threading").Lock()
    results_status: dict[str, dict[str, Any]] = {}

    def _gpu_worker(gpu_idx: int) -> None:
        while True:
            with queue_lock:
                if not queue:
                    return
                sid = queue.popleft()
            shard_dir = run_dir / sid
            shard_dir.mkdir(parents=True, exist_ok=True)
            clear_stale_shard_markers(shard_dir)
            cfg_path = shard_dir / "shard_config.json"
            cfg_obj = {
                "shard": sid,
                "mode": args.mode,
                "gpu_idx": gpu_idx,
                "out_dir": str(shard_dir),
                "results_root": str(run_dir),
                "qwen_model": args.qwen_model,
                "flux2_model": args.flux2_model,
                "clip_model": args.clip_model,
                "skip_qwen": args.skip_qwen,
                "skip_flux2": args.skip_flux2,
            }
            cfg_path.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            log_path = logs_dir / f"{sid}.log"

            env = dict(os.environ)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_DATASETS_OFFLINE"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["MULTIH20_MAX_USED_MIB"] = str(args.max_used_mib)
            env["PYTHONPATH"] = str(REPO_ROOT) + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

            print(f"[START {sid} @ GPU {gpu_idx}] -> {log_path}", flush=True)
            t_s0 = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    [sys.executable, "-u", "-m", "h20_suite._worker", "--shard", sid, "--cfg", str(cfg_path)],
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
            results_status[sid] = {
                "shard": sid,
                "gpu_idx": gpu_idx,
                "returncode": proc.returncode,
                "status": st_lbl,
                "wall_s": round(wall_s, 1),
                "log_path": str(log_path),
            }
            print(f"[DONE  {sid} @ GPU {gpu_idx}] status={st_lbl} wall={wall_s:.1f}s rc={proc.returncode}", flush=True)
            if proc.returncode != 0:
                print(f"--- Tail of {log_path} ---\n{_tail_file(log_path, 15)}\n---", file=sys.stderr, flush=True)
            with queue_lock:
                has_more = bool(queue)
            if has_more:
                try:
                    wait_gpu_idle(gpu_idx, max_used_mib=args.max_used_mib, timeout_s=15.0, poll_interval_s=1.0)
                except Exception:
                    pass

    active_gpus = list(dict.fromkeys(idle_gpus))[: len(todo_shards)]
    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        futs = [pool.submit(_gpu_worker, g) for g in active_gpus]
        for f in futs:
            f.result()

    sum_out = _load_summarizer().summarize_run_directory(run_dir)
    total_wall = time.perf_counter() - t_all0
    print(f"\nCompleted in {total_wall:.1f}s. Summary written to:\n  {sum_out['summary_md']}\n", flush=True)

    any_failed = any(v["returncode"] != 0 for v in results_status.values())
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
