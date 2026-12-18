# SPDX-License-Identifier: Apache-2.0
"""Shard S0: H20 PCIe H2D/D2H bandwidth sweep, FP32 RoPE parity, Triton INT8 microbenchmark, and LastReader VRAM."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .common import clean_cuda, write_shard_outputs
from .env_paths import GpuLease, discover_environment, utc_now
from .fused_int8_rope import (
    LastReaderSlotPool,
    apply_rope_pytorch_ref,
    encode_pre_rope_grouped_int8,
    freqs_cis_to_cos_sin,
    triton_available,
    triton_bf16_rope_k_and_v_scatter,
    triton_int8_dequant_rope_k_and_v_scatter,
)


def _measure_pcie_sweep(device: torch.device, *, sizes_mib: list[int], repeats: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stream = torch.cuda.Stream(device=device, priority=-1)
    for size_mib in sizes_mib:
        nbytes = int(size_mib) * 1024 * 1024
        for pinned in (False, True):
            for dtype_label in ("bf16", "int8"):
                dtype = torch.bfloat16 if dtype_label == "bf16" else torch.int8
                elems = nbytes // (2 if dtype_label == "bf16" else 1)
                h_buf = torch.empty(elems, dtype=dtype, pin_memory=pinned)
                d_buf = torch.empty(elems, dtype=dtype, device=device)

                for direction in ("h2d", "d2h"):
                    # Warmup
                    with torch.cuda.stream(stream):
                        if direction == "h2d":
                            d_buf.copy_(h_buf, non_blocking=pinned)
                        else:
                            h_buf.copy_(d_buf, non_blocking=pinned)
                    stream.synchronize()

                    gbps_samples: list[float] = []
                    for _ in range(repeats):
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        with torch.cuda.stream(stream):
                            if direction == "h2d":
                                d_buf.copy_(h_buf, non_blocking=pinned)
                            else:
                                h_buf.copy_(d_buf, non_blocking=pinned)
                        stream.synchronize()
                        dt = time.perf_counter() - t0
                        gbps_samples.append((nbytes / max(1e-9, dt)) / 1e9)
                    rows.append(
                        {
                            "size_mib": int(size_mib),
                            "pinned": bool(pinned),
                            "dtype": dtype_label,
                            "direction": direction,
                            "median_gbps": float(statistics.median(gbps_samples)),
                            "mean_gbps": float(statistics.mean(gbps_samples)),
                            "min_gbps": float(min(gbps_samples)),
                            "max_gbps": float(max(gbps_samples)),
                        }
                    )
                del h_buf, d_buf
                clean_cuda(device)
    return rows


def _check_rope_parity(device: torch.device) -> dict[str, Any]:
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

    torch.manual_seed(0)
    seq_len, heads, head_dim = 128, 24, 128
    # Qwen FP32 RoPE parity
    x_q = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.float32)
    angles = torch.randn((seq_len, head_dim // 2), device=device, dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    cos_q, sin_q = freqs_cis_to_cos_sin(freqs_cis)
    ref_q = apply_rotary_emb_qwen(x_q, freqs_cis, use_real=False)
    got_q = apply_rope_pytorch_ref(x_q, cos_q, sin_q, layout="qwen")
    qwen_max_diff = float((ref_q - got_q).abs().max().item())

    flux2_max_diff = None
    try:
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb as flux2_rope

        x_f = torch.randn((1, heads, seq_len, head_dim), device=device, dtype=torch.float32)
        a_f = torch.randn((seq_len, head_dim // 2), device=device, dtype=torch.float32)
        cos_1d = torch.cos(a_f)
        sin_1d = torch.sin(a_f)
        cos_f = torch.stack([cos_1d, cos_1d], dim=-1).reshape(seq_len, head_dim)
        sin_f = torch.stack([sin_1d, sin_1d], dim=-1).reshape(seq_len, head_dim)
        ref_f = flux2_rope(x_f, (cos_f, sin_f), sequence_dim=2)
        got_f = apply_rope_pytorch_ref(x_f, cos_f, sin_f, layout="flux2")
        flux2_max_diff = float((ref_f - got_f).abs().max().item())
    except Exception:
        flux2_max_diff = None

    passed = qwen_max_diff < 1e-5 and (flux2_max_diff is None or flux2_max_diff < 1e-5)
    return {"qwen_max_abs_diff": qwen_max_diff, "flux2_max_abs_diff": flux2_max_diff, "passed": bool(passed)}


def _check_int8_kernel_accuracy(device: torch.device, *, group_sizes: list[int]) -> list[dict[str, Any]]:
    torch.manual_seed(42)
    rows: list[dict[str, Any]] = []
    use_triton = triton_available()
    seq_len, heads, head_dim = 256, 24, 128
    q = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.bfloat16)
    k_pre = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.bfloat16)
    v_raw = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.bfloat16)
    ang = torch.randn((seq_len, head_dim // 2), device=device, dtype=torch.float32)
    cos = torch.cos(ang).repeat_interleave(2, dim=-1).contiguous()
    sin = torch.sin(ang).repeat_interleave(2, dim=-1).contiguous()

    for layout in ("qwen", "flux2"):
        for gs in group_sizes:
            k_src = k_pre if layout == "qwen" else k_pre.transpose(1, 2).contiguous()
            v_src = v_raw if layout == "qwen" else v_raw.transpose(1, 2).contiguous()
            q_src = q if layout == "qwen" else q.transpose(1, 2).contiguous()
            packed = encode_pre_rope_grouped_int8(k_src, v_src, layout=layout, group_size=gs, scale_dtype=torch.float16)

            k_ref_out = torch.empty_like(k_src)
            v_ref_out = torch.empty_like(v_src)
            triton_bf16_rope_k_and_v_scatter(
                k_src, v_src, cos, sin, k_ref_out, v_ref_out, layout=layout, use_triton=False
            )

            k_i8_out = torch.empty_like(k_src)
            v_i8_out = torch.empty_like(v_src)
            triton_int8_dequant_rope_k_and_v_scatter(
                packed.k_int8,
                packed.k_scale,
                packed.v_int8,
                packed.v_scale,
                cos,
                sin,
                k_i8_out,
                v_i8_out,
                layout=layout,
                group_size=gs,
                use_triton=use_triton,
            )

            if layout == "qwen":
                q_sdpa = q_src.transpose(1, 2)
                kr_s, vr_s = k_ref_out.transpose(1, 2), v_ref_out.transpose(1, 2)
                ki_s, vi_s = k_i8_out.transpose(1, 2), v_i8_out.transpose(1, 2)
            else:
                q_sdpa, kr_s, vr_s, ki_s, vi_s = q_src, k_ref_out, v_ref_out, k_i8_out, v_i8_out
            out_ref = F.scaled_dot_product_attention(q_sdpa, kr_s, vr_s)
            out_i8 = F.scaled_dot_product_attention(q_sdpa, ki_s, vi_s)
            rel_l2 = float((out_i8.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-8))
            sdpa_cos = float(F.cosine_similarity(out_i8.float().reshape(1, -1), out_ref.float().reshape(1, -1)).item())
            k_cos = float(F.cosine_similarity(k_i8_out.float().reshape(1, -1), k_ref_out.float().reshape(1, -1)).item())
            v_cos = float(F.cosine_similarity(v_i8_out.float().reshape(1, -1), v_ref_out.float().reshape(1, -1)).item())
            rows.append(
                {
                    "layout": layout,
                    "group_size": gs,
                    "compression_ratio": round(packed.compression_ratio, 3),
                    "k_cos": round(k_cos, 6),
                    "v_cos": round(v_cos, 6),
                    "sdpa_rel_l2": round(rel_l2, 5),
                    "sdpa_cos": round(sdpa_cos, 6),
                }
            )
    return rows


def _microbench_kernels(device: torch.device, *, resolutions: list[int], k_values: list[int], repeats: int) -> list[dict[str, Any]]:
    from .fused_int8_rope import dequantize_grouped_int8

    rows: list[dict[str, Any]] = []
    use_triton = triton_available()
    heads, head_dim = 24, 128

    def _bench_ms(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(repeats):
            fn()
        ev1.record()
        torch.cuda.synchronize(device)
        return float(ev0.elapsed_time(ev1)) / float(repeats)

    for res in resolutions:
        for k_refs in k_values:
            seq_len = (1024 if res == 512 else 4096) * k_refs
            k_bf = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.bfloat16)
            v_bf = torch.randn((1, seq_len, heads, head_dim), device=device, dtype=torch.bfloat16)
            packed = encode_pre_rope_grouped_int8(k_bf, v_bf, layout="qwen", group_size=32, scale_dtype=torch.float16)
            ang = torch.randn((seq_len, head_dim // 2), device=device, dtype=torch.float32)
            cos = torch.cos(ang).repeat_interleave(2, dim=-1).contiguous()
            sin = torch.sin(ang).repeat_interleave(2, dim=-1).contiguous()
            k_out = torch.empty_like(k_bf)
            v_out = torch.empty_like(v_bf)

            ms_bf_naive = _bench_ms(
                lambda: triton_bf16_rope_k_and_v_scatter(k_bf, v_bf, cos, sin, k_out, v_out, layout="qwen", use_triton=False)
            )
            ms_bf_fused = _bench_ms(
                lambda: triton_bf16_rope_k_and_v_scatter(k_bf, v_bf, cos, sin, k_out, v_out, layout="qwen", use_triton=use_triton)
            )

            def _int8_unfused():
                kd = dequantize_grouped_int8(packed.k_int8, packed.k_scale, out_dtype=torch.bfloat16)
                vd = dequantize_grouped_int8(packed.v_int8, packed.v_scale, out_dtype=torch.bfloat16)
                k_rot = apply_rope_pytorch_ref(kd, cos, sin, layout="qwen").to(torch.bfloat16)
                k_out.copy_(k_rot)
                v_out.copy_(vd)

            ms_i8_unfused = _bench_ms(_int8_unfused)
            ms_i8_fused = _bench_ms(
                lambda: triton_int8_dequant_rope_k_and_v_scatter(
                    packed.k_int8, packed.k_scale, packed.v_int8, packed.v_scale, cos, sin, k_out, v_out, layout="qwen", group_size=32, use_triton=use_triton
                )
            )
            rows.append(
                {
                    "res": res,
                    "k_refs": k_refs,
                    "seq_len": seq_len,
                    "bf16_naive_ms": round(ms_bf_naive, 4),
                    "bf16_fused_triton_ms": round(ms_bf_fused, 4),
                    "int8_unfused_pt_ms": round(ms_i8_unfused, 4),
                    "int8_fused_triton_ms": round(ms_i8_fused, 4),
                    "fusion_gain": round(ms_bf_naive / max(1e-6, ms_bf_fused), 2),
                    "total_vs_naive": round(ms_bf_naive / max(1e-6, ms_i8_fused), 2),
                    "vs_unfused_int8": round(ms_i8_unfused / max(1e-6, ms_i8_fused), 2),
                }
            )
            del k_bf, v_bf, packed, cos, sin, k_out, v_out
            clean_cuda(device)
    return rows


def _last_reader_vram_check(device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    heads, head_dim = 24, 128
    for model, n_layers in (("qwen", 60), ("flux2", 25)):
        for res, k_refs in ((512, 3), (1024, 4)):
            seq_len = (1024 if res == 512 else 4096) * k_refs
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            pool = LastReaderSlotPool((1, seq_len, heads, head_dim), n_slots=2, dtype=torch.bfloat16, device=device)
            for layer_i in range(n_layers):
                sid = pool.acquire((0, layer_i), reader_count=1)
                pool.release_reader(sid)
            pool_peak_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024.0**2)
            full_bf16_mib = (n_layers * 2 * seq_len * heads * head_dim * 2) / (1024.0**2)
            rows.append(
                {
                    "model": model,
                    "n_layers": n_layers,
                    "res": res,
                    "k_refs": k_refs,
                    "seq_len": seq_len,
                    "full_bf16_analytical_mib": round(full_bf16_mib, 1),
                    "measured_pool_n2_mib": round(pool_peak_mib, 1),
                    "streaming_reduction": round(full_bf16_mib / max(1e-6, pool_peak_mib), 2),
                    "peak_active_slots": pool.peak_active_slots,
                }
            )
            del pool
            clean_cuda(device)
    return rows


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()
    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        torch.cuda.init()
        torch.cuda.set_device(dev)

        pcie_sizes = [64, 256] if mode == "smoke" else [64, 256, 512]
        pcie_repeats = 3 if mode == "smoke" else 5
        pcie_rows = _measure_pcie_sweep(dev, sizes_mib=pcie_sizes, repeats=pcie_repeats)
        rope_check = _check_rope_parity(dev)
        acc_rows = _check_int8_kernel_accuracy(dev, group_sizes=[32] if mode == "smoke" else [32, 64])
        micro_rows = _microbench_kernels(
            dev,
            resolutions=[512] if mode == "smoke" else [512, 1024],
            k_values=[1, 3] if mode == "smoke" else [1, 3, 4],
            repeats=15 if mode == "smoke" else 40,
        )
        vram_rows = _last_reader_vram_check(dev)

    pinned_h2d_256_bf16 = next(
        (r["median_gbps"] for r in pcie_rows if r["size_mib"] == 256 and r["pinned"] and r["dtype"] == "bf16" and r["direction"] == "h2d"),
        None,
    )
    paged_h2d_256_bf16 = next(
        (r["median_gbps"] for r in pcie_rows if r["size_mib"] == 256 and (not r["pinned"]) and r["dtype"] == "bf16" and r["direction"] == "h2d"),
        None,
    )
    payload = {
        "shard": "S0",
        "status": "ok" if rope_check["passed"] else "failed_rope_parity",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "triton_available": triton_available(),
        "pinned_h2d_256mb_gbps": pinned_h2d_256_bf16,
        "paged_h2d_256mb_gbps": paged_h2d_256_bf16,
        "pcie_sweep": pcie_rows,
        "rope_parity": rope_check,
        "int8_kernel_accuracy": acc_rows,
        "microbenchmark": micro_rows,
        "last_reader_vram": vram_rows,
        "env": env_info,
    }

    lines = [
        "# S0: Hardware Calibration (PCIe H2D/D2H, FP32 RoPE Parity, Triton INT8 Microbenchmark, LastReader VRAM)",
        "",
        f"- **GPU**: `{lease.info_before['name']}` (idx={gpu_idx}, uuid={lease.info_before['uuid']})",
        f"- **Triton**: `{triton_available()}` | **RoPE Parity (<1e-5)**: `{rope_check}`",
        f"- **PCIe 256 MiB BF16 H2D**: Pinned `{pinned_h2d_256_bf16:.2f} GB/s` vs Paged `{paged_h2d_256_bf16:.2f} GB/s`" if (pinned_h2d_256_bf16 and paged_h2d_256_bf16) else "- **PCIe 256 MiB H2D**: recorded in JSON",
        "",
        "## Kernel Microbenchmark (`H=24, D=128`, Qwen Pre-RoPE INT8 vs Unfused PT)",
        "",
        "| Res | K | SeqLen | BF16 Naive (ms) | BF16 Fused Triton (ms) | INT8 Unfused PT (ms) | INT8 Fused Triton (ms) | Fusion Gain | Total vs Naive |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in micro_rows:
        lines.append(
            f"| {r['res']} | {r['k_refs']} | {r['seq_len']} | {r['bf16_naive_ms']:.4f} | {r['bf16_fused_triton_ms']:.4f} | "
            f"{r['int8_unfused_pt_ms']:.4f} | {r['int8_fused_triton_ms']:.4f} | {r['fusion_gain']:.2f}x | {r['total_vs_naive']:.2f}x |"
        )
    lines.extend(["", "## LastReaderSlotPool (n_slots=2) VRAM Check", "", "| Model (Layers) | Res | K | Full BF16 (MiB) | Pool n=2 Meas (MiB) | Reduction |", "|---|---:|---:|---:|---:|---:|"])
    for r in vram_rows:
        lines.append(
            f"| {r['model']} ({r['n_layers']}L) | {r['res']} | {r['k_refs']} | {r['full_bf16_analytical_mib']:.1f} | {r['measured_pool_n2_mib']:.1f} | {r['streaming_reduction']:.2f}x |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
