# SPDX-License-Identifier: Apache-2.0
"""Aggregate S0-S6 H20 shard JSONs into compact, copy-pasteable h20_summary.md and h20_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SHARD_ORDER = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")


def _fmt(val: Any, spec: str = ".3f", default: str = "n/a") -> str:
    if val is None:
        return default
    try:
        return format(float(val), spec)
    except (TypeError, ValueError):
        return str(val)


def summarize_run_directory(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    plan_path = run_dir / "RUN_PLAN.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}

    shards: dict[str, dict[str, Any]] = {}
    for sid in SHARD_ORDER:
        res_path = run_dir / sid / "result.json"
        if res_path.is_file():
            shards[sid] = json.loads(res_path.read_text(encoding="utf-8"))

    overview: list[dict[str, Any]] = []
    for sid in SHARD_ORDER:
        if sid not in shards:
            continue
        d = shards[sid]
        gpu_info = d.get("gpu") or {}
        overview.append(
            {
                "shard": sid,
                "status": d.get("status"),
                "mode": d.get("mode"),
                "gpu_index": gpu_info.get("gpu_index"),
                "gpu_name": gpu_info.get("name"),
                "gpu_uuid": gpu_info.get("uuid"),
                "wall_seconds": d.get("wall_seconds"),
            }
        )

    md_lines: list[str] = [
        "# H20 Multi-Reference Multi-Round Experiment Summary",
        "",
        f"- **Run Dir**: `{run_dir}`",
        f"- **Host**: `{plan.get('host', overview[0].get('gpu_name', 'unknown') if overview else 'unknown')}`",
        f"- **Mode**: `{plan.get('mode', shards.get('S0', {}).get('mode', 'unknown'))}`",
        "",
        "## Shard Execution Overview",
        "",
        "| Shard | Status | GPU | Wall(s) |",
        "|---|---|---|---:|",
    ]
    for row in overview:
        gpu_lbl = f"GPU{row['gpu_index']} ({row['gpu_name']})" if row.get("gpu_index") is not None else "-"
        md_lines.append(f"| {row['shard']} | `{row['status']}` | {gpu_lbl} | {_fmt(row['wall_seconds'], '.1f', '-')} |")

    # S0
    if "S0" in shards and shards["S0"].get("status") == "ok":
        s0 = shards["S0"]
        md_lines.extend(
            [
                "",
                "## S0: Hardware & Fused Kernel Calibration",
                "",
                f"- **256 MiB BF16 H2D**: Pinned `{_fmt(s0.get('pinned_h2d_256mb_gbps'), '.2f')} GB/s` vs Paged `{_fmt(s0.get('paged_h2d_256mb_gbps'), '.2f')} GB/s`",
                f"- **RoPE Parity (<1e-5)**: `qwen={_fmt(s0.get('rope_parity', {}).get('qwen_max_abs_diff'), '.2e')}`, `passed={s0.get('rope_parity', {}).get('passed')}`",
                "",
                "| Res | K | BF16 Naive (ms) | INT8 Fused Triton (ms) | Total Speedup | Pool n=2 Reduction |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        vram_map = {(r["model"], r["res"], r["k_refs"]): r for r in s0.get("last_reader_vram", [])}
        for r in s0.get("microbenchmark", []):
            vr = vram_map.get(("qwen", r["res"], r["k_refs"]))
            red = f"{vr['streaming_reduction']:.1f}x" if vr else "-"
            md_lines.append(
                f"| {r['res']} | {r['k_refs']} | {r['bf16_naive_ms']:.4f} | {r['int8_fused_triton_ms']:.4f} | {r['total_vs_naive']:.2f}x | {red} |"
            )

    # S1
    if "S1" in shards and shards["S1"].get("status") == "ok":
        s1 = shards["S1"]
        md_lines.extend(
            [
                "",
                "## S1: Qwen-2509 Zero-Offload Waterfall & C1+C2-ViT",
                "",
                "| Res | Case | K | Pre/VAE/ViT/LLM(s) | Denoise(s) | Dec(s) | Total(s) | Non-Denoise % | Peak VRAM(MiB) |",
                "|---:|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s1.get("waterfall", []):
            fe_str = f"{r['preprocess_s']:.2f}/{r['vae_enc_s']:.2f}/{r['vit_s']:.2f}/{r['vlm_llm_s']:.2f}"
            md_lines.append(
                f"| {r['res']} | {r['case_id']} | {r['k']} | {fe_str} | {r['denoise_s']:.3f} | {r['vae_decode_s']:.3f} | "
                f"{r['total_request_s']:.3f} | {100.0*r['non_denoise_share']:.1f}% | {r['peak_vram_mib']:.1f} |"
            )
        if s1.get("c1_c2_vit_abba"):
            md_lines.extend(
                [
                    "",
                    "| Res | Case | FE Speedup | Full Req Speedup | Embeds MaxDiff | Exact RGB Match |",
                    "|---:|---|---:|---:|---:|---|",
                ]
            )
            for r in s1["c1_c2_vit_abba"]:
                md_lines.append(
                    f"| {r['res']} | {r['case_id']} | {r['frontend_speedup']:.2f}x | {r['full_req_speedup']:.3f}x | "
                    f"{r['prompt_embeds_max_diff']:.2e} | {r['exact_rgb_sha_match']} |"
                )

    # S2
    if "S2" in shards and shards["S2"].get("status") == "ok":
        s2 = shards["S2"]
        md_lines.extend(
            [
                "",
                "## S2: Qwen-2509 Late50 Mechanism Controls & 4-Tier Supply Ladder",
                "",
                "| Arm | N | PSNR | SSIM | LPIPS | LPIPS<=0.05 | MAC Speedup | Denoise(s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s2.get("mechanism_summary", []):
            md_lines.append(
                f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {r['mean_ssim']:.4f} | "
                f"{_fmt(r.get('mean_lpips'), '.4f')} | {r['lpips_le_005']} | {r['mean_mac_speedup']:.3f}x | {r['mean_denoise_s']:.3f} |"
            )
        md_lines.extend(
            [
                "",
                "| Ladder Tier | Denoise(s) | Total(s) | E2E Speedup | H2D (MiB) | Sync Wait(s) | Max VRAM(MiB) | LPIPS |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s2.get("ladder_summary", []):
            md_lines.append(
                f"| {r['tier']} | {r['mean_denoise_s']:.3f} | {r['mean_total_s']:.3f} | {r['mean_e2e_speedup']:.3f}x | "
                f"{r['mean_h2d_mib']:.1f} | {r['mean_h2d_wait_s']:.4f} | {r['max_peak_vram_mib']:.1f} | {_fmt(r.get('mean_lpips'), '.4f')} |"
            )

    # S3
    if "S3" in shards and shards["S3"].get("status") == "ok":
        s3 = shards["S3"]
        md_lines.extend(
            [
                "",
                "## S3: Qwen-2509 R=5 Multi-Round Session Amortization",
                "",
                "| Session | Res | K | Arm | Bank (MiB) | Cum Total(s) | Speedup | Break-Even | Mean LPIPS | Max VRAM(MiB) |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s3.get("summary", []):
            be_s = "-" if r.get("break_even_round") is None else f"r={r['break_even_round']}"
            mb_s = "-" if "capture_mib" not in r else f"{r['capture_mib']:.1f}"
            md_lines.append(
                f"| {r['session']} | {r['res']} | {r['k_refs']} | {r['arm']} | {mb_s} | {r['cum_total_s']:.3f} | "
                f"{r['session_speedup']:.3f}x | {be_s} | {_fmt(r.get('mean_target_lpips'), '.4f')} | {r['max_peak_vram_mib']:.1f} |"
            )

    # S4
    if "S4" in shards and shards["S4"].get("status") == "ok":
        s4 = shards["S4"]
        md_lines.extend(
            [
                "",
                "## S4: FLUX.2-klein-4B Selective Late23 INT8 Closure & 2-Session Contention",
                "",
                f"- **Unthrottled PCIe H2D**: `{_fmt(s4.get('unthrottled_h2d_gbps'), '.2f')} GB/s`",
                "",
                "| Arm (512^2) | N | PSNR | LPIPS | LPIPS<=0.05 | Denoise(s) | Total(s) | E2E Speedup | H2D (MiB) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in s4.get("ladder_summary_512", []):
            md_lines.append(
                f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {_fmt(r.get('mean_lpips'), '.4f')} | "
                f"{r['lpips_le_005']} | {r['mean_denoise_s']:.4f} | {r['mean_total_s']:.4f} | {r['mean_e2e_speedup']:.3f}x | {r['mean_h2d_mib']:.1f} |"
            )
        if s4.get("source_selective_stats"):
            src0 = s4["source_selective_stats"][0]
            md_lines.append(
                f"\n- **Selective `(2,3)` Sample (`{src0['case_id']}`)**: Native `{src0['native_source_s']:.3f}s` -> "
                f"Capture INT8 `{src0['capture_int8_total_s']:.3f}s` (`{src0['late23_int8_mib']:.1f} MiB` vs BF16 `{src0['late23_bf16_mib']:.1f} MiB`, `{src0['compression_ratio']:.2f}x`)"
            )
        if s4.get("r5_amortization"):
            md_lines.extend(["", "| R5 Case | Arm | Cum Total(s) | Speedup | Break-Even | Mean LPIPS | Fallback |", "|---|---|---:|---:|---:|---:|---:|"])
            for r in s4["r5_amortization"]:
                be_s = "-" if r.get("break_even_round") is None else f"r={r['break_even_round']}"
                md_lines.append(
                    f"| {r['case_id']} | {r['arm']} | {r['cum_total_s']:.3f} | {r['session_speedup']:.3f}x | {be_s} | {_fmt(r.get('mean_lpips'), '.4f')} | {100.0*r['fallback_rate']:.0f}% |"
                )
        if s4.get("contention"):
            md_lines.extend(["", "| Res | BW | Policy | Throughput (req/s) | P95(s) | Overlap | Fallback |", "|---:|---|---|---:|---:|---:|---:|"])
            for r in s4["contention"]:
                md_lines.append(
                    f"| {r['res']} | {r['effective_bw_label']} | {r['policy']} | {r['throughput_req_s']:.3f} | "
                    f"{r['p95_latency_s']:.3f} | {100.0*r['h2d_overlap_efficiency']:.1f}% | {100.0*r['fallback_rate']:.1f}% |"
                )

    # S5
    if "S5" in shards and shards["S5"].get("status") == "ok":
        s5 = shards["S5"]
        md_lines.extend(["", "## S5: Probe C (Swap Coupling) & Probe E (Late Retirement)", "", "| Model | Swap | Dir | Recompute % | PSNR | LPIPS | Ghost dCLIP |", "|---|---|---|---:|---:|---:|---:|"])
        for r in s5.get("probe_c_swap", []):
            md_lines.append(
                f"| {r['model']} | {r['swap_id']} | {r['direction']} | {r['recompute_pct']}% | "
                f"{r['psnr']:.3f} | {_fmt(r.get('lpips'), '.4f')} | {_fmt(r.get('ghost_delta_clip'), '+.4f')} |"
            )
        if s5.get("probe_e_retire"):
            md_lines.extend(["", "| Model | Case | Retired Ref | Step | PSNR | LPIPS | RGB Mean Shift | MAC Speedup |", "|---|---|---:|---:|---:|---:|---:|---:|"])
            for r in s5["probe_e_retire"]:
                md_lines.append(
                    f"| {r['model']} | {r['case_id']} | {r['retired_ref_idx']} | {r['retire_step']} | "
                    f"{r['psnr']:.3f} | {_fmt(r.get('lpips'), '.4f')} | {r['delta_rgb_mean_abs']:.2f} | {r['mac_speedup']:.3f}x |"
                )

    # S6
    if "S6" in shards and shards["S6"].get("status") == "ok":
        s6 = shards["S6"]
        md_lines.extend(["", "## S6: Holdout12 Disjoint Validation"])
        for lbl, key in (("Qwen-2509", "qwen_summary"), ("FLUX.2-klein-4B", "flux2_summary")):
            rows = s6.get(key, [])
            if rows:
                md_lines.extend(["", f"### {lbl}", "", "| Arm | N | PSNR | LPIPS | LPIPS<=0.05 | Total(s) | E2E Speedup |", "|---|---:|---:|---:|---:|---:|---:|"])
                for r in rows:
                    md_lines.append(
                        f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {_fmt(r.get('mean_lpips'), '.4f')} | "
                        f"{r['lpips_le_005']} | {r['mean_total_s']:.3f} | {r['mean_e2e_speedup']:.3f}x |"
                    )

    # S7
    if "S7" in shards and shards["S7"].get("status") == "ok":
        s7 = shards["S7"]
        md_lines.extend(["", "## S7: Long-Term Roadmap Closure (Add/Drop, Token Pruning, Probe B, R=10 & Simulator)"])
        if s7.get("s4_add_drop_remap"):
            md_lines.extend(["", "| Model | Op | PSNR | LPIPS | CLIP | E2E Speedup |", "|---|---|---:|---:|---:|---:|"])
            for r in s7["s4_add_drop_remap"]:
                md_lines.append(
                    f"| {r['model']} | {r['op']} | {r['psnr']:.3f} | {_fmt(r.get('lpips'), '.4f')} | {_fmt(r.get('clip_sim'), '.4f')} | {r['e2e_speedup']:.3f}x |"
                )
        if s7.get("probe_e2_token_prune"):
            md_lines.extend(["", "| Case | Token Prune Arm | Kept | Eff KV (MiB) | PSNR | LPIPS | RGB Shift | MAC Speedup |", "|---|---|---:|---:|---:|---:|---:|---:|"])
            for r in s7["probe_e2_token_prune"]:
                md_lines.append(
                    f"| {r['case_id']} | {r['arm']} | {r['kept_ratio']:.2f} | {r['effective_kv_mib']:.1f} | {r['psnr']:.3f} | {_fmt(r.get('lpips'), '.4f')} | {r['delta_rgb_mean_abs']:.2f} | {r['mac_speedup']:.3f}x |"
                )
        if s7.get("probe_b_selective_sca"):
            md_lines.extend(["", "| Model | Case | Hetero | Arm | PSNR | LPIPS | MAC Speedup | E2E Speedup |", "|---|---|---:|---|---:|---:|---:|---:|"])
            for r in s7["probe_b_selective_sca"]:
                md_lines.append(
                    f"| {r['model']} | {r['case_id']} | {r['drift_heterogeneity_ratio']:.2f}x | {r['arm']} | {r['psnr']:.3f} | {_fmt(r.get('lpips'), '.4f')} | {r['mac_speedup']:.3f}x | {r['e2e_speedup']:.3f}x |"
                )
        if s7.get("multitenant_simulator"):
            md_lines.extend(["", "| N | R | RAM(GiB) | BW(GB/s) | Policy | Throughput(req/s) | P95(s) | Fallback |", "|---:|---:|---:|---:|---|---:|---:|---:|"])
            for r in [x for x in s7["multitenant_simulator"] if x["s5_share"] == 0.3 and x["ram_gib"] == 32][:15]:
                md_lines.append(
                    f"| {r['n_tenants']} | {r['r_rounds']} | {r['ram_gib']} | {r['bw_gbps']} | {r['policy']} | {r['throughput_req_s']:.3f} | {r['p95_lat_s']:.3f} | {100.0*r['fallback_rate']:.1f}% |"
                )

    md_text = "\n".join(md_lines) + "\n"
    (run_dir / "h20_summary.md").write_text(md_text, encoding="utf-8")
    summary_obj = {"run_dir": str(run_dir), "overview": overview, "shards": shards}
    (run_dir / "h20_summary.json").write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")
    return {"summary_md": str(run_dir / "h20_summary.md"), "summary_json": str(run_dir / "h20_summary.json"), "overview": overview}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an H20 run directory into h20_summary.md")
    parser.add_argument("run_dir", type=Path, help="Output directory produced by run_h20.sh")
    args = parser.parse_args()
    out = summarize_run_directory(args.run_dir)
    print(f"Wrote {out['summary_md']} and {out['summary_json']}")


if __name__ == "__main__":
    main()
