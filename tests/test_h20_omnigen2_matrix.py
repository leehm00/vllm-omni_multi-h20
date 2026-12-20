# SPDX-License-Identifier: Apache-2.0
"""Real tests covering OmniGen2 Pre-RoPE SCA, H6 matrix closure, ImgEdit ingestion, runner CLI, and summarizer."""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import os
import subprocess
import symtable
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite import h6_matrix_closure as h6_mod
from h20_suite.env_paths import _first_existing_dataset_dir
from h20_suite.flux2_runtime import (
    Flux2PreRopeStepBank,
    SCARefPlan,
    _run_transformer_step,
    install_sca_processors,
)
from h20_suite.fused_int8_rope import (
    LastReaderSlotPool,
    apply_rope_pytorch_ref,
    encode_pre_rope_grouped_int8,
    triton_int8_dequant_rope_k_and_v_scatter,
)
from h20_suite.naive_baselines import DBCacheConfig, DBCacheStats, RegionEConfig, ToCaConfig, run_flux2_online_plus_cachedit
from h20_suite.omnigen2_runtime import (
    OMNIGEN2_DEFAULT_NEG_PROMPT,
    OMNIGEN2_GROUP_SIZE,
    OMNIGEN2_PROBE_LAYERS,
    OmniGen2Bundle,
    OmniGen2ZeroDriftFrontendCache,
    PerRefOmniGen2SCARuntime,
    PreRopeOmniGen2KVBank,
    build_omnigen2_schedule,
    load_omnigen2_custom_modules,
    run_omnigen2_cachedit,
    run_omnigen2_naive_regione,
    run_omnigen2_online_plus_cachedit,
    run_omnigen2_teacache,
    run_omnigen2_toca,
)
from h20_suite.online_selector import GpuOnlineDriftObserver, GpuSketchBank, OnlineSelectorConfig
from h20_suite.public_datasets import load_imgedit_sessions
from h20_suite.common import load_multiref_bundle
from h20_suite.v2_helpers import warmup_omnigen2_runtime
from scripts.summarize_h20_v2 import _normalise_arm, summarize_v2_run_directory


def _defined_module_names(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


def test_repo_symtable_lexical_scope_and_kwarg_audit() -> None:
    builtin_names = set(dir(builtins)) | {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__cached__",
        "__loader__",
        "__annotations__",
    }
    py_files = sorted((REPO_ROOT / "h20_suite").glob("*.py")) + sorted((REPO_ROOT / "scripts").glob("*.py"))
    assert py_files
    scope_issues: list[str] = []
    import_issues: list[str] = []

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        top = symtable.symtable(src, str(path), "exec")

        def _walk_st(st: symtable.SymbolTable, outer_bound: set[str]) -> None:
            bound = set(outer_bound)
            for sym in st.get_symbols():
                if sym.is_assigned() or sym.is_parameter() or sym.is_imported() or sym.is_declared_global() or sym.is_nonlocal():
                    bound.add(sym.get_name())
            for sym in st.get_symbols():
                if sym.is_referenced() and not (
                    sym.is_assigned() or sym.is_parameter() or sym.is_imported() or sym.is_local() or sym.is_free()
                ):
                    name = sym.get_name()
                    if name not in bound and name not in builtin_names:
                        scope_issues.append(f"{path.name}:{st.get_name()}:{name}")
            child_outer = bound if st.get_type() != "class" else outer_bound
            for ch in st.get_children():
                _walk_st(ch, child_outer)

        _walk_st(top, set())

        if path.parent.name == "h20_suite":
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    mod_file = path.parent / f"{node.module}.py"
                    pkg_init = path.parent / node.module / "__init__.py"
                    target = mod_file if mod_file.is_file() else (pkg_init if pkg_init.is_file() else None)
                    if target is None:
                        import_issues.append(f"{path.name}: missing relative module .{node.module}")
                        continue
                    exported = _defined_module_names(target)
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in exported:
                            import_issues.append(f"{path.name}:{node.lineno}: missing {alias.name} in .{node.module}")

    assert scope_issues == []
    assert import_issues == []

    # Cross-module keyword contracts fixed from earlier bugs
    assert "num_inference_steps" in inspect.signature(warmup_omnigen2_runtime).parameters
    assert "num_inference_steps" in inspect.signature(run_omnigen2_online_plus_cachedit).parameters
    assert "total_steps" in inspect.signature(_run_transformer_step).parameters
    assert "dbcache_cfg" in inspect.signature(_run_transformer_step).parameters
    assert "packed_int8" in inspect.signature(run_flux2_online_plus_cachedit).parameters


def test_h6_step_layout_calibration_and_r5_targets(tmp_path: Path) -> None:
    lay28 = h6_mod._step_layout(28, 32)
    assert lay28["probe_step"] == 7
    assert lay28["within_anchor_step"] == 13
    assert lay28["reuse_start_cross"] == 14
    assert lay28["late25_start"] == 21
    assert lay28["reg_warmup"] == 6
    assert lay28["reg_post"] == 2
    assert lay28["reg_refresh"] == (16,)
    assert lay28["db_warmup"] == 4
    assert lay28["toca_refresh"] == 4
    assert lay28["probe_layers"] == OMNIGEN2_PROBE_LAYERS

    lay50 = h6_mod._step_layout(50, 32)
    assert 0 <= lay50["probe_step"] <= lay50["within_anchor_step"] < lay50["reuse_start_cross"] < lay50["late25_start"] < 50

    lay10 = h6_mod._step_layout(10, 32)
    assert 0 <= lay10["probe_step"] <= lay10["within_anchor_step"] < lay10["reuse_start_cross"] < lay10["late25_start"] < 10

    f_cal = h6_mod._ensure_full_baseline_cal({}, "flux2", 25)
    q_cal = h6_mod._ensure_full_baseline_cal({}, "qwen", 60)
    for cal in (f_cal, q_cal):
        assert {"teacache", "toca", "regione"}.issubset(cal.keys())
        assert cal["toca"]["safe_fresh_ratio"] > 0

    o_cal = h6_mod._load_omnigen2_cal({"model_type": "omnigen2"}, tmp_path / "H6O_scale", mode="formal", n_layers=32)
    assert {"online_cross", "strong_within", "teacache", "cache_dit", "toca", "regione"}.issubset(o_cal.keys())
    assert o_cal["steps"] == 28

    dev6_ids = {c["id"] for c in load_multiref_bundle("multiref_dev6")["cases"]}
    assert {"dev_mo2", "dev_mc1", "dev_sco1"}.issubset(dev6_ids)


def test_fused_int8_rope_d120_gs30_parity() -> None:
    torch.manual_seed(42)
    b, h, m, d = 1, 7, 12, 120
    k = torch.randn((b, m, h, d), dtype=torch.float32) * 0.8
    v = torch.randn((b, m, h, d), dtype=torch.float32) * 0.8
    # fused_int8_rope names the [B, S, H, D] layout "qwen" (OmniGen2 uses the same layout)
    pack = encode_pre_rope_grouped_int8(k, v, layout="qwen", group_size=OMNIGEN2_GROUP_SIZE).pack_contiguous()
    assert pack.is_packed is True
    assert pack.group_size == 30

    ang = torch.linspace(0.0, 1.4, m).unsqueeze(-1).repeat(1, d // 2)
    cos = torch.cos(ang).repeat_interleave(2, dim=-1).contiguous()
    sin = torch.sin(ang).repeat_interleave(2, dim=-1).contiguous()

    k_out = torch.zeros((b, 20, h, d), dtype=torch.float32)
    v_out = torch.zeros((b, 20, h, d), dtype=torch.float32)
    triton_int8_dequant_rope_k_and_v_scatter(
        pack.k_int8,
        pack.k_scale,
        pack.v_int8,
        pack.v_scale,
        cos,
        sin,
        k_out,
        v_out,
        layout="qwen",
        group_size=OMNIGEN2_GROUP_SIZE,
        dst_offset=4,
        use_triton=False,
    )

    # Exact FP32 unquantized reference after RoPE
    k_ref_rot = apply_rope_pytorch_ref(k, cos, sin, layout="qwen")
    k_slice = k_out[:, 4 : 4 + m, :, :]
    v_slice = v_out[:, 4 : 4 + m, :, :]
    k_cos = float(F.cosine_similarity(k_ref_rot.reshape(1, -1), k_slice.reshape(1, -1)).item())
    v_cos = float(F.cosine_similarity(v.reshape(1, -1), v_slice.reshape(1, -1)).item())
    assert float((k_ref_rot - k_slice).abs().max().item()) < 0.05
    assert float((v - v_slice).abs().max().item()) < 0.05
    assert k_cos > 0.999 and v_cos > 0.999


def test_omnigen2_tiny_real_transformer_all_arms_and_frontend_cache() -> None:
    model_dir = Path("/mnt/sda1/models/OmniGen2")
    if not (model_dir / "transformer" / "transformer_omnigen2.py").is_file():
        pytest.skip("OmniGen2 custom transformer module not found")

    torch.manual_seed(17)
    tr_mod, sc_mod = load_omnigen2_custom_modules(model_dir)
    # head_dim = 240 // 2 = 120, matching real OmniGen2 group_size=30 with GQA 2:1 (kv_heads=1)
    tr = tr_mod.OmniGen2Transformer2DModel(
        patch_size=2,
        in_channels=16,
        hidden_size=240,
        num_layers=4,
        num_refiner_layers=1,
        num_attention_heads=2,
        num_kv_heads=1,
        multiple_of=64,
        axes_dim_rope=(40, 40, 40),
        axes_lens=(256, 256, 256),
        text_feat_dim=64,
        timestep_scale=1000.0,
    ).to(dtype=torch.bfloat16)
    tr.eval()

    # The upstream OmniGen2 module routes RMSNorm to a Triton kernel whenever triton is installed, which cannot
    # run on CPU tensors. Swap in an equivalent pure-PyTorch RMSNorm for this CPU unit test.
    def _cpu_rms_forward(mod: nn.Module):
        def _fwd(x: torch.Tensor, residual: torch.Tensor | None = None, prenorm: bool = False, residual_in_fp32: bool = False):
            if residual is not None:
                x = x + residual
            xf = x.float()
            w = mod.weight.float()
            if getattr(mod, "zero_centered_weight", False):
                w = w + 1.0
            y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(mod.eps)) * w).to(x.dtype)
            return (y, x) if prenorm else y

        return _fwd

    n_patched = 0
    for sub in tr.modules():
        if type(sub).__name__ == "RMSNorm" and hasattr(sub, "weight") and hasattr(sub, "eps"):
            sub.forward = _cpu_rms_forward(sub)  # type: ignore[method-assign]
            n_patched += 1
    assert n_patched > 0
    freqs_cis = tr_mod.OmniGen2RotaryPosEmbed.get_freqs_cis((40, 40, 40), (256, 256, 256), theta=10000)
    scheduler = sc_mod.FlowMatchEulerDiscreteScheduler.from_pretrained(str(model_dir / "scheduler"), local_files_only=True)

    class _StubVAE:
        dtype = torch.bfloat16
        config = SimpleNamespace(shift_factor=0.0, scaling_factor=0.5)

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            z = F.avg_pool2d(x, kernel_size=8, stride=8).repeat(1, 6, 1, 1)[:, :16].to(torch.bfloat16)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z))

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            up = F.interpolate(z[:, :3].float(), scale_factor=8, mode="nearest").clamp(-1.0, 1.0)
            return (up.to(torch.bfloat16),)

    class _StubVisual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(12, 64, bias=False)
            self.calls = 0

        def forward(
            self,
            pixel_values: torch.Tensor,
            grid_thw: torch.Tensor | None = None,
            return_dict: bool = True,
            output_hidden_states: bool = False,
        ):
            self.calls += 1
            feat = self.proj(pixel_values.float())
            assert grid_thw is not None
            counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
            chunks = torch.split(feat, [int(c) for c in counts], dim=0)
            pooled = torch.cat([ch.mean(dim=0, keepdim=True) for ch in chunks], dim=0)
            if not return_dict:
                return (feat, pooled)
            return BaseModelOutputWithPooling(last_hidden_state=feat, pooler_output=pooled)

    class _StubMLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _StubVisual()
            self.emb = nn.Embedding(512, 64)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            output_hidden_states: bool = True,
            use_cache: bool = False,
        ):
            hs = self.emb(input_ids % 512)
            if pixel_values is not None and image_grid_thw is not None:
                vis_out = self.visual(pixel_values, grid_thw=image_grid_thw, return_dict=True)
                hs = hs + 0.05 * vis_out.pooler_output.mean(dim=0, keepdim=True).unsqueeze(1)
            return SimpleNamespace(hidden_states=(hs,))

    class _Batch(dict):
        def to(self, dev: Any) -> "_Batch":
            return _Batch({k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in self.items()})

        def __getattr__(self, item: str) -> Any:
            return self[item]

    class _StubTokenizer:
        def __call__(
            self,
            txt: str,
            *,
            padding: str = "longest",
            max_length: int = 512,
            truncation: bool = True,
            return_tensors: str = "pt",
        ) -> _Batch:
            # Make negative prompt longer (16 toks) than short positive prompt ("a") to test max_pos_seq.
            toks = [((ord(ch) % 200) + 1) for ch in txt[:max_length]] or [1]
            if len(toks) < 6:
                n_len = 4
            elif "deformed" in txt:
                n_len = 16
            else:
                n_len = min(max_length, max(6, len(txt) // 3))
            ids = torch.tensor([[(toks[i % len(toks)]) for i in range(n_len)]], dtype=torch.long)
            mask = torch.ones((1, n_len), dtype=torch.bool)
            return _Batch({"input_ids": ids, "attention_mask": mask})

    class _StubProcessor:
        def __init__(self) -> None:
            self.tokenizer = _StubTokenizer()

        def apply_chat_template(self, msgs: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = False) -> str:
            text_parts = [
                str(c.get("text", ""))
                for m in msgs
                if isinstance(m.get("content"), list)
                for c in m["content"]
                if c.get("type") == "text"
            ]
            return "".join(text_parts)

        def __call__(
            self,
            *,
            text: list[str],
            images: list[Image.Image] | None = None,
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> _Batch:
            raw_txt = text[0]
            # Short prompt trigger -> pos_len=4 < neg_len=16; longer prompt -> pos_len=24 > neg_len=16
            n_len = 4 if raw_txt.strip() == "a" else 24
            ids = torch.tensor([[((ord(raw_txt[i % max(1, len(raw_txt))]) % 200) + 1) for i in range(n_len)]], dtype=torch.long)
            mask = torch.ones((1, n_len), dtype=torch.bool)
            out: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if images:
                # 4 tokens per image (grid 1x2x2) -> 1 pooled token per image
                pv = torch.stack(
                    [torch.full((4, 12), float((idx + 1) * 0.1 + np.asarray(im).mean() / 255.0)) for idx, im in enumerate(images)],
                    dim=0,
                ).reshape(-1, 12)
                grid = torch.tensor([[1, 2, 2] for _ in images], dtype=torch.long)
                out["pixel_values"] = pv
                out["image_grid_thw"] = grid
            return _Batch(out)

    bundle = OmniGen2Bundle(
        transformer=tr,
        vae=_StubVAE(),
        mllm=_StubMLLM(),
        processor=_StubProcessor(),
        scheduler=scheduler,
        freqs_cis=freqs_cis,
        device=torch.device("cpu"),
        transformer_mod=tr_mod,
    )
    rt = PerRefOmniGen2SCARuntime(bundle, height=64, width=64, text_guidance_scale=3.0, image_guidance_scale=1.5)
    img0 = Image.new("RGB", (64, 64), (210, 40, 40))
    img1 = Image.new("RGB", (64, 64), (40, 210, 90))
    imgs = [img0, img1]
    hashes = ["h_ref0", "h_ref1"]
    long_prompt = "Place the red cube cleanly beside the green cylinder in bright light"

    orig_fwd = tr.forward
    orig_blk_fwds = [blk.forward for blk in tr.layers]

    # 1. Native vs Capture + Sketch Bank
    n_steps = 6
    im_nat, _, st_nat = rt.generate(
        imgs, long_prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Native", 2, steps=n_steps),
        num_inference_steps=n_steps, seed=3, uninstrumented=True,
    )
    cap_calls = tuple(c for s in range(3, n_steps) for b in range(2) for c in (s * 2 + b,))
    im_cap, bank0, st_cap = rt.generate(
        imgs, long_prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Native", 2, steps=n_steps),
        num_inference_steps=n_steps, capture_cross_calls=cap_calls, capture_dtype="int8",
        packed_int8=True, capture_sketch_step=1, capture_sketch_layers=(0, 2), seed=3,
    )
    assert im_nat is not None and im_cap is not None and bank0 is not None
    assert int(np.max(np.abs(np.asarray(im_nat, dtype=np.int16) - np.asarray(im_cap, dtype=np.int16)))) <= 1
    assert len(bank0.entries) > 0
    assert st_cap["sketch_bank"] is not None
    assert rt._active_ctx is None

    # 2. Cross-WholeBundle with pos_len > neg_len AND ultra-short pos_len < neg_len (async_h2d_int8 + resident)
    sched_cross = build_omnigen2_schedule("Cross-WholeBundle", 2, steps=n_steps)
    for prompt_variant, mode_sup in ((long_prompt, "async_h2d_int8"), ("a", "resident"), ("a", "async_h2d_int8")):
        im_cr, _, st_cr = rt.generate(
            imgs, prompt_variant, image_hashes=hashes, schedule=sched_cross,
            num_inference_steps=n_steps, supply_mode=mode_sup, cross_bank=bank0, packed_int8=True, seed=3,
        )
        assert im_cr is not None
        assert st_cr["theoretical_macs_speedup"] > 1.0
        assert rt._active_ctx is None

    # 3. Strong-Within-PerRef
    im_w, _, st_w = rt.generate(
        imgs, long_prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Within-Late50", 2, steps=n_steps),
        num_inference_steps=n_steps, seed=3,
    )
    assert im_w is not None and st_w["theoretical_macs_speedup"] > 1.0

    # 4. Online-PerRef-FullSystem + OmniGen2ZeroDriftFrontendCache (C1 + C2 + _neg_embeds isolation)
    cross_cfg = OnlineSelectorConfig(
        model="omnigen2", mode="cross", probe_step=1, probe_layers=(0, 2),
        tau_reuse=10.0, tau_fallback=100.0, always_keep_top1_fresh_if_hetero=None,
        reuse_start_cross=3, within_anchor_step=2,
    )
    fe = OmniGen2ZeroDriftFrontendCache()
    vis_calls_before = bundle.mllm.visual.calls
    obs1 = GpuOnlineDriftObserver(cfg=cross_cfg, sketch_banks=[st_cap["sketch_bank"]], n_refs=2, device=torch.device("cpu"))
    im_on1, _, st_on1 = rt.generate(
        imgs, long_prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Native", 2, steps=n_steps),
        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        online_observer=obs1, seed=3,
    )
    assert st_on1["online_decision"] is not None
    assert fe.c1_misses == 2 and bundle.mllm.visual.calls > vis_calls_before
    vis_calls_after_cold = bundle.mllm.visual.calls
    assert OMNIGEN2_DEFAULT_NEG_PROMPT in fe._neg_embeds

    obs2 = GpuOnlineDriftObserver(cfg=cross_cfg, sketch_banks=[st_cap["sketch_bank"]], n_refs=2, device=torch.device("cpu"))
    im_on2, _, _ = rt.generate(
        imgs, long_prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Native", 2, steps=n_steps),
        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs2, seed=3,
    )
    assert fe.c1_hits == 2
    assert fe._vit_delegate.vit_hits == 2
    assert bundle.mllm.visual.calls == vis_calls_after_cold  # ViT fully skipped on the warm call
    assert np.array_equal(np.asarray(im_on1), np.asarray(im_on2))

    # Different negative prompt must NOT read cached default _neg_embeds
    obs3 = GpuOnlineDriftObserver(cfg=cross_cfg, sketch_banks=[st_cap["sketch_bank"]], n_refs=2, device=torch.device("cpu"))
    alt_neg = "custom alternative negative prompt"
    rt.generate(
        imgs, long_prompt, image_hashes=hashes, negative_prompt=alt_neg,
        schedule=build_omnigen2_schedule("Native", 2, steps=n_steps),
        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs3, seed=3,
    )
    assert alt_neg in fe._neg_embeds
    assert not torch.equal(fe._neg_embeds[OMNIGEN2_DEFAULT_NEG_PROMPT], fe._neg_embeds[alt_neg])

    # 5. Combined-Online+CacheDiT & all naive external baselines
    dc_cfg = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=2, residual_diff_threshold=0.5)
    im_cb, st_cb = run_omnigen2_online_plus_cachedit(
        rt, images=imgs, image_hashes=hashes, prompt=long_prompt, seed=3, cross_bank=bank0,
        sketch_banks=[st_cap["sketch_bank"]], cross_cfg=cross_cfg, dbcache_cfg=dc_cfg,
        frontend_cache=fe, num_inference_steps=n_steps,
    )
    assert im_cb is not None and "cachedit_stats" in st_cb and rt._dbcache_ctrl is None

    im_tc, _ = run_omnigen2_teacache(
        rt, images=imgs, image_hashes=hashes, prompt=long_prompt, seed=3,
        rel_l1_thresh=0.1, coefficients=(1.0, 0.0), num_inference_steps=n_steps,
    )
    im_cd, _ = run_omnigen2_cachedit(
        rt, images=imgs, image_hashes=hashes, prompt=long_prompt, seed=3, cfg_spec=dc_cfg, num_inference_steps=n_steps,
    )
    im_to, _ = run_omnigen2_toca(
        rt, images=imgs, image_hashes=hashes, prompt=long_prompt, seed=3,
        cfg_spec=ToCaConfig(num_steps=n_steps, num_layers=len(tr.layers), fresh_ratio=0.5, fresh_threshold=2),
        num_inference_steps=n_steps,
    )
    im_re, st_re = run_omnigen2_naive_regione(
        rt, images=imgs, image_hashes=hashes, prompt=long_prompt, seed=3,
        cfg_spec=RegionEConfig(
            num_inference_steps=n_steps, warmup_step=2, post_step=1, refresh_steps=(4,),
            partition_threshold=0.8, cache_threshold=1.0, erosion_dilation=True, enable_avd=True,
        ),
    )
    assert all(im is not None for im in (im_tc, im_cd, im_to, im_re))
    assert st_re["regione_stats"]["avd_reuse_steps"] <= 2
    assert tr.forward == orig_fwd
    assert [blk.forward for blk in tr.layers] == orig_blk_fwds


def test_flux2_run_transformer_step_dbcache_and_active_sig_reset() -> None:
    torch.manual_seed(9)
    mf = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        timestep_guidance_channels=16,
        mlp_ratio=2.0,
        axes_dims_rope=(4, 4, 4, 4),
        guidance_embeds=False,
    )
    mf.eval()
    dual_p, single_p, orig_d, orig_s = install_sca_processors(mf)
    try:
        noisy = torch.randn((1, 4, 16))
        lat_ids = torch.zeros((1, 4, 4), dtype=torch.long)
        lat_ids[0, :, 1] = torch.tensor([0, 0, 1, 1])
        lat_ids[0, :, 2] = torch.tensor([0, 1, 0, 1])
        r0 = torch.randn((1, 4, 16))
        r1 = torch.randn((1, 4, 16))
        r0_ids = lat_ids.clone()
        r0_ids[0, :, 0] = 10
        r1_ids = lat_ids.clone()
        r1_ids[0, :, 0] = 20
        txt = torch.randn((1, 5, 32))
        txt_ids = torch.zeros((1, 5, 4), dtype=torch.long)

        with torch.no_grad():
            rot_nat = {0: mf.pos_embed(r0_ids[0]), 1: mf.pos_embed(r1_ids[0])}
            rot_f32 = {k: (v[0].float().contiguous(), v[1].float().contiguous()) for k, v in rot_nat.items()}
            bank = Flux2PreRopeStepBank(payload_dtype="bf16", pin_memory=False)
            # txt(5) + noisy(4) + ref0(4) + ref1(4) = 17 joint tokens; leave headroom
            pool = LastReaderSlotPool((1, 32, 2, 16), n_slots=2, dtype=torch.float32, device="cpu")
            db_cfg = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=2, residual_diff_threshold=10.0)
            db_stats = DBCacheStats(model="flux2-klein-4b", config=db_cfg, total_blocks=4)

            # Step 0: both refs fresh/captured -> active_sig = ((0, 1), ())
            plans_0 = {0: SCARefPlan(ref_idx=0), 1: SCARefPlan(ref_idx=1)}
            out0, _ = _run_transformer_step(
                mf, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[r0, r1], ref_ids_list=[r0_ids, r1_ids],
                ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
                timestep=torch.tensor([1.0]), step_idx=0, plans=plans_0, cross_bank=None, within_kv_by_ref={},
                capture_refs={0, 1}, within_capture_refs=set(), capture_bank=bank, capture_stream=None,
                supply_mode="native", resident_gpu_bank={}, ring_buf=None, slot_pool=pool, use_triton=False,
                    dual_procs=dual_p, single_procs=single_p, dbcache_cfg=db_cfg, dbcache_stats=db_stats, total_steps=4,
            )
            assert db_stats.branches["default"].last_active_sig == ((0, 1), ())

            # Step 1: ref 0 switches to cross reuse -> active_sig changes to ((1,), ()) and must reset cache
            plans_1 = {0: SCARefPlan(ref_idx=0, reuse_steps=(1, 2), anchor_step=0, source_round=0), 1: SCARefPlan(ref_idx=1)}
            out1, _ = _run_transformer_step(
                mf, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[r0, r1], ref_ids_list=[r0_ids, r1_ids],
                ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
                timestep=torch.tensor([0.6]), step_idx=1, plans=plans_1, cross_bank=bank, within_kv_by_ref={},
                capture_refs=set(), within_capture_refs=set(), capture_bank=None, capture_stream=None,
                supply_mode="resident", resident_gpu_bank=dict(bank.entries), ring_buf=None, slot_pool=pool, use_triton=False,
                    dual_procs=dual_p, single_procs=single_p, dbcache_cfg=db_cfg, dbcache_stats=db_stats, total_steps=4,
            )
            assert db_stats.branches["default"].last_active_sig == ((1,), ())
            assert db_stats.branches["default"].continuous_cached == 0

            # Step 2: same active_sig ((1,), ()) and high threshold -> DBCache skips middle/tail blocks cleanly
            out2, _ = _run_transformer_step(
                mf, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[r0, r1], ref_ids_list=[r0_ids, r1_ids],
                ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
                timestep=torch.tensor([0.2]), step_idx=2, plans=plans_1, cross_bank=bank, within_kv_by_ref={},
                capture_refs=set(), within_capture_refs=set(), capture_bank=None, capture_stream=None,
                supply_mode="resident", resident_gpu_bank=dict(bank.entries), ring_buf=None, slot_pool=pool, use_triton=False,
                    dual_procs=dual_p, single_procs=single_p, dbcache_cfg=db_cfg, dbcache_stats=db_stats, total_steps=4,
            )
            assert out0.shape == out1.shape == out2.shape == (1, 4, 16)
            assert torch.isfinite(out2).all()
            assert db_stats.skipped_calls >= 1
    finally:
        for b, p in zip(mf.transformer_blocks, orig_d):
            b.attn.processor = p
        for b, p in zip(mf.single_transformer_blocks, orig_s):
            b.attn.processor = p


def test_load_imgedit_sessions_singleturn_multiturn_and_flat_columns(tmp_path: Path) -> None:
    ds_root = tmp_path / "ImgEdit"
    mt_dir = ds_root / "Multiturn"
    st_dir = ds_root / "Singleturn"
    mt_dir.mkdir(parents=True)
    st_dir.mkdir(parents=True)

    img_a = mt_dir / "src_a.png"
    img_b = st_dir / "src_b.png"
    Image.new("RGB", (64, 64), (180, 60, 40)).save(img_a)
    Image.new("RGB", (64, 64), (40, 120, 200)).save(img_b)

    # Nested multi-turn JSONL + flat numbered multi-turn row (ori_img + prompt_1/prompt_2)
    mt_rows = [
        {
            "id": "nested_1",
            "ori_img": "src_a.png",
            "category": "object",
            "turns": [
                {"turn_index": 1, "instruction": "Add a silver spoon"},
                {"turn_index": 2, "instruction": "Change lighting to warm sunset"},
            ],
        },
        {
            "id": "flat_2",
            "ori_img": "src_a.png",
            "category": "style",
            "prompt_1": "Turn the cup ceramic",
            "prompt_2": "Place it on dark oak wood",
        },
    ]
    (mt_dir / "multiturn.jsonl").write_text("\n".join(json.dumps(r) for r in mt_rows) + "\n", encoding="utf-8")

    st_rows = [
        {"id": "st_1", "image": "src_b.png", "prompt": "Add clouds in sky", "category": "env"},
        {"id": "st_2", "image": "src_b.png", "prompt": "Make contrast higher", "category": "env"},
    ]
    (st_dir / "singleturn.jsonl").write_text("\n".join(json.dumps(r) for r in st_rows) + "\n", encoding="utf-8")

    found = _first_existing_dataset_dir([ds_root])
    assert found == ds_root

    # With Multiturn/ present, nested + flat numbered rows are ingested as native_multiturn sessions.
    sessions = load_imgedit_sessions(ds_root, max_sessions=10)
    assert len(sessions) == 2
    ids = {s.case_id for s in sessions}
    assert "ie_nested_1" in ids
    assert "ie_flat_2" in ids
    flat_sess = next(s for s in sessions if s.case_id == "ie_flat_2")
    assert [t["instruction"] for t in flat_sess.turns] == ["Turn the cup ceramic", "Place it on dark oak wood"]

    # Without Multiturn/, Singleturn/ groups multiple instructions for the same source image into a multi-round session.
    st_only_root = tmp_path / "ImgEditSingleOnly"
    st_only_sub = st_only_root / "Singleturn"
    st_only_sub.mkdir(parents=True)
    Image.new("RGB", (64, 64), (40, 120, 200)).save(st_only_sub / "src_b.png")
    (st_only_sub / "singleturn.jsonl").write_text("\n".join(json.dumps(r) for r in st_rows) + "\n", encoding="utf-8")
    grp_sessions = load_imgedit_sessions(st_only_root, max_sessions=10)
    assert len(grp_sessions) == 1
    assert grp_sessions[0].session_type == "grouped_multiround"
    assert [t["instruction"] for t in grp_sessions[0].turns] == ["Add clouds in sky", "Make contrast higher"]


def test_run_h20_matrix_closure_sh_cli_and_idempotent_resume(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "run_h20_matrix_closure.sh"
    bn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert bn.returncode == 0, bn.stderr

    log_file = tmp_path / "invocations.log"
    fake_py = tmp_path / "fake_python.sh"
    fake_py.write_text(
        "#!/usr/bin/env bash\n"
        f'if [[ "${{1:-}}" == "-" ]]; then exec "{sys.executable}" "$@"; fi\n'
        f'echo "$*" >> "{log_file}"\n'
        'exit 0\n',
        encoding="utf-8",
    )
    os.chmod(fake_py, 0o755)

    def _run_sh(*args: str) -> list[str]:
        log_file.unlink(missing_ok=True)
        res = subprocess.run(
            ["bash", str(script), *args],
            env={**os.environ, "PYTHON_BIN": str(fake_py)},
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        return log_file.read_text(encoding="utf-8").splitlines()

    # 1. Custom --shards must appear only once
    lines = _run_sh("--mode", "smoke", "--out-dir", str(tmp_path / "run_a"), "--shards", "H6O_cal", "H6O_val")
    v2_cmd = lines[0].split()
    assert v2_cmd.count("--shards") == 1
    assert "H6O_cal" in v2_cmd and "H6O_val" in v2_cmd

    # 2. Resume legacy H4DF missing Combined-Online+CacheDiT -> inject --force-shards H4DF once
    res_dir = tmp_path / "resume_dir"
    (res_dir / "H4DF").mkdir(parents=True)
    (res_dir / "H4DF" / "result.json").write_text(
        json.dumps({"status": "ok", "rows": [{"arm": "Native"}, {"arm": "TeaCache-Safe"}]}),
        encoding="utf-8",
    )
    lines2 = _run_sh("--mode", "formal", "--resume", str(res_dir))
    v2_cmd2 = lines2[0].split()
    assert "--force-shards" in v2_cmd2
    assert "H4DF" in v2_cmd2[v2_cmd2.index("--force-shards") + 1 :]

    # 3. Resume with --shards H6O_cal MUST NOT auto-inject --force-shards H4DF
    lines3 = _run_sh("--mode", "formal", "--resume", str(res_dir), "--shards", "H6O_cal")
    assert "--force-shards" not in lines3[0].split()

    # 4. Once H4DF already includes Combined-Online+CacheDiT -> idempotent (no --force-shards)
    (res_dir / "H4DF" / "result.json").write_text(
        json.dumps({"status": "ok", "rows": [{"arm": "Native"}, {"arm": "Combined-Online+CacheDiT"}]}),
        encoding="utf-8",
    )
    lines4 = _run_sh("--mode", "formal", "--resume", str(res_dir))
    assert "--force-shards" not in lines4[0].split()


def test_summarize_h20_v2_main_matrix_dedup_exact_tables_and_latex(tmp_path: Path) -> None:
    assert _normalise_arm("Cross-Fixed-Safe") == "Cross-Fixed-Safe"
    assert _normalise_arm("Online-PerRef") == "Online-PerRef-FullSystem"
    assert _normalise_arm("Online-PerRef-AsyncPackedINT8") == "Online-PerRef-FullSystem"

    def _dump(shard_id: str, payload: dict[str, Any]) -> None:
        sd = tmp_path / shard_id
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps({"shard": shard_id, "status": "ok", **payload}), encoding="utf-8")

    # Overlapping Final36 rows across H3FQ_a, H4BQ_f36_a, H6Q_f36_ortho_a
    eids = ["c1_r1", "c1_r2"]
    _dump("H3FQ_a", {"rows": [
        {"eval_id": eids[0], "case_id": "c1", "round_idx": 1, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": eids[1], "case_id": "c1", "round_idx": 2, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": eids[0], "case_id": "c1", "round_idx": 1, "arm": "Online-PerRef-AsyncPackedINT8", "psnr": 31.0, "mse": 0.00079, "exact_match": False, "lpips": 0.025, "e2e_speedup": 1.21, "mac_speedup": 1.32},
    ]})
    _dump("H4BQ_f36_a", {"rows": [
        {"eval_id": eids[0], "case_id": "c1", "category": "multi_object", "round_idx": 1, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "denoise_s": 0.9, "total_request_s": 1.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": eids[1], "case_id": "c1", "category": "multi_object", "round_idx": 2, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "denoise_s": 0.9, "total_request_s": 1.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"eval_id": eids[0], "case_id": "c1", "category": "multi_object", "round_idx": 1, "arm": "Online-PerRef-FullSystem", "psnr": 31.5, "mse": 0.00071, "exact_match": False, "lpips": 0.022, "denoise_s": 0.7, "total_request_s": 0.8, "e2e_speedup": 1.25, "mac_speedup": 1.34},
    ]})
    _dump("H6Q_f36_ortho_a", {
        "rows": [
            {"eval_id": eids[0], "case_id": "c1", "round_idx": 1, "arm": "Combined-Online+CacheDiT", "psnr": 30.2, "mse": 0.00095, "exact_match": False, "lpips": 0.031, "e2e_speedup": 1.55, "mac_speedup": 1.65},
            {"eval_id": eids[0], "case_id": "c1", "round_idx": 1, "arm": "Cross-Fixed-Safe", "psnr": 28.0, "mse": 0.00158, "exact_match": False, "lpips": 0.055, "e2e_speedup": 1.15, "mac_speedup": 1.18},
        ],
        "r5_sessions": [
            {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "Native", "cum_total_s": 140.0, "amortized_speedup": 1.0, "break_even_round": None, "mean_lpips": 0.0, "worst_lpips": 0.0, "fallback_rate": 0.0},
            {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "Combined-Online+CacheDiT", "cum_total_s": 88.0, "amortized_speedup": 1.59, "break_even_round": 1, "mean_lpips": 0.028, "worst_lpips": 0.041, "fallback_rate": 0.0},
        ],
    })
    _dump("H4BQ_val", {
        "val12": {"rows": [], "arm_summary": []},
        "r5_sessions": [
            {"model": "qwen-2509", "case_id": "dev_mo2", "k_refs": 2, "rounds": 5, "arm": "Native", "cum_total_s": 140.0, "amortized_speedup": 1.0, "break_even_round": None, "mean_lpips": 0.0, "worst_lpips": 0.0, "fallback_rate": 0.0},
        ],
    })

    # H4DF public multi-turn rows (MagicBrush + ImgEdit, both protocols, H4D-style mses/exact_flags + RegionE-4Step-NoAVD)
    _dump("H4DF", {"rows": [
        {"model": "flux2-klein-4b", "dataset": "MagicBrush", "case_id": "mb1", "protocol": "Chained-Anchored-MultiTurn", "arm": "Native", "mse_psnr": None, "finite_psnr": None, "exact_match_rate": 1.0, "mses": [0.0, 0.0], "exact_flags": [True, True], "mean_lpips": 0.0, "amortized_speedup": 1.0, "cum_total_s": 2.0, "fallback_rate": 0.0, "c1_hit_rate": 0.0},
        {"model": "flux2-klein-4b", "dataset": "MagicBrush", "case_id": "mb1", "protocol": "Chained-Anchored-MultiTurn", "arm": "RegionE-4Step-NoAVD", "mse_psnr": 21.5, "finite_psnr": 21.5, "exact_match_rate": 0.0, "mses": [0.007, 0.007], "exact_flags": [False, False], "mean_lpips": 0.11, "amortized_speedup": 1.32, "cum_total_s": 1.5, "fallback_rate": 0.0, "c1_hit_rate": 0.0},
        {"model": "flux2-klein-4b", "dataset": "ImgEdit", "case_id": "ie1", "protocol": "FixedOrig-MultiRound", "arm": "RegionE-4Step-NoAVD", "mse_psnr": 25.0, "finite_psnr": 25.0, "exact_match_rate": 0.0, "mses": [0.003, 0.003], "exact_flags": [False, False], "mean_lpips": 0.06, "amortized_speedup": 1.28, "cum_total_s": 1.6, "fallback_rate": 0.0, "c1_hit_rate": 0.0},
    ], "summary": []})

    # Overlapping dense scaling rows across (512, 2) and (1024, 4)
    _dump("H5F_scale", {"rows": [
        {"model": "flux2-klein-4b", "case_id": "dev_mo2", "k_refs": 2, "resolution": 512, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "total_request_s": 1.6, "denoise_s": 1.4, "denoise_speedup": 1.0, "e2e_speedup": 1.0, "mac_speedup": 1.0, "fallback_mode": "full_fresh", "h2d_mib": 0.0},
    ]})
    _dump("H6F_scale_all", {"rows": [
        {"model": "flux2-klein-4b", "case_id": "dev_mo2", "k_refs": 2, "resolution": 512, "arm": "Native", "psnr": 999.0, "mse": 0.0, "exact_match": True, "lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0},
        {"model": "flux2-klein-4b", "case_id": "dev_mo2", "k_refs": 2, "resolution": 512, "arm": "RegionE-4Step-NoAVD", "psnr": 20.4, "mse": 0.0091, "exact_match": False, "lpips": 0.14, "e2e_speedup": 1.29, "mac_speedup": 1.20},
        {"model": "flux2-klein-4b", "case_id": "dev_k4", "k_refs": 4, "resolution": 1024, "arm": "RegionE-4Step-NoAVD", "psnr": 22.1, "mse": 0.0061, "exact_match": False, "lpips": 0.09, "e2e_speedup": 1.48, "mac_speedup": 1.35},
    ]})
    _dump("H6O_val", {"val12": {"rows": [], "arm_summary": []}, "r5_sessions": []})

    out = summarize_v2_run_directory(tmp_path)
    matrix = json.loads(out["main_matrix_json"].read_text(encoding="utf-8"))
    md_summary = out["summary_md"].read_text(encoding="utf-8")
    md_matrix = out["main_matrix_md"].read_text(encoding="utf-8")
    tex_matrix = out["main_matrix_tex"].read_text(encoding="utf-8")

    assert "## H6: OmniGen2 & Full Matrix Closure" in md_summary
    t1 = matrix["tables"][0]
    assert t1["aligned_points"] == 2
    q_nat = next(r for r in t1["rows"] if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Native")
    q_on = next(r for r in t1["rows"] if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Online-PerRef-FullSystem")
    assert q_nat["n"] == 2  # deduplicated across H3FQ_a and H4BQ_f36_a
    assert q_on["n"] == 1
    assert next(r for r in t1["rows"] if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Cross-WholeBundle")["n"] == 0

    # Native renders Exact, never 999.00
    assert "| Qwen-Image-Edit-2509 | Native | Native | 2 | Exact |" in md_matrix
    assert "999.00" not in md_matrix

    # Table 3 separates Dataset x Protocol and retains RegionE-4Step-NoAVD + Exact Native
    t3_rows = matrix["tables"][2]["rows"]
    mb_chain_nat = next(
        r for r in t3_rows
        if r["model"] == "FLUX.2-klein-4B" and r["dataset"] == "MagicBrush" and r["protocol"] == "Chained-Anchored-MultiTurn" and r["arm"] == "Native"
    )
    mb_chain_reg = next(
        r for r in t3_rows
        if r["model"] == "FLUX.2-klein-4B" and r["dataset"] == "MagicBrush" and r["protocol"] == "Chained-Anchored-MultiTurn" and r["arm"] == "RegionE-4Step-NoAVD"
    )
    ie_fixed_reg = next(
        r for r in t3_rows
        if r["model"] == "FLUX.2-klein-4B" and r["dataset"] == "ImgEdit" and r["protocol"] == "FixedOrig-MultiRound" and r["arm"] == "RegionE-4Step-NoAVD"
    )
    assert mb_chain_nat["exact_match_rate"] == 1.0
    assert abs(mb_chain_reg["lpips"] - 0.11) < 1e-4
    assert abs(ie_fixed_reg["lpips"] - 0.06) < 1e-4

    # Table 4 deduplicates R=5 Native
    t4_nat = next(r for r in matrix["tables"][3]["rows"] if r["model"] == "Qwen-Image-Edit-2509" and r["arm"] == "Native")
    assert t4_nat["n"] == 1

    # Table 5 separates Model x Res x K and retains RegionE-4Step-NoAVD
    t5_rows = matrix["tables"][4]["rows"]
    f512 = next(r for r in t5_rows if r["model"] == "FLUX.2-klein-4B" and r["resolution"] == 512 and r["k_refs"] == 2 and r["arm"] == "RegionE-4Step-NoAVD")
    f1024 = next(r for r in t5_rows if r["model"] == "FLUX.2-klein-4B" and r["resolution"] == 1024 and r["k_refs"] == 4 and r["arm"] == "RegionE-4Step-NoAVD")
    f512_nat = next(r for r in t5_rows if r["model"] == "FLUX.2-klein-4B" and r["resolution"] == 512 and r["k_refs"] == 2 and r["arm"] == "Native")
    assert f512_nat["n"] == 1
    assert abs(f512["lpips"] - 0.14) < 1e-4
    assert abs(f1024["lpips"] - 0.09) < 1e-4

    # Valid LaTeX $\le$ escaping
    assert r"$\\le$" not in tex_matrix
    assert r"$\le$" in tex_matrix


def test_aligned_final_rows_infers_round_idx_and_structural_na_rendering(tmp_path: Path) -> None:
    from scripts.summarize_h20_v2 import STRUCTURALLY_NA_MODEL_ARMS, _aligned_final_rows, _infer_round_idx

    rows = [
        {"eval_id": "c1_r1", "arm": "TeaCache-Safe"},
        {"eval_id": "c1_r2", "arm": "TeaCache-Safe"},
        {"eval_id": "c1_r3", "arm": "TeaCache-Safe"},
        {"eval_id": "c2_p1", "round_idx": 1, "arm": "TeaCache-Safe"},
    ]
    assert [_infer_round_idx(r) for r in rows] == [1, 2, 3, 1]
    aligned = _aligned_final_rows(rows)
    assert [r["eval_id"] for r in aligned] == ["c1_r1", "c1_r2", "c2_p1"]

    sd = tmp_path / "H4BF"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "result.json").write_text(
        json.dumps(
            {
                "shard": "H4BF",
                "status": "ok",
                "val12": {"rows": []},
                "final36": {
                    "rows": [
                        {"eval_id": "c1_r1", "case_id": "c1", "arm": "TeaCache-Safe", "psnr": 25.0, "mse": 0.003, "lpips": 0.04, "total_request_s": 0.8, "e2e_speedup": 1.2, "mac_speedup": 1.3},
                        {"eval_id": "c1_r2", "case_id": "c1", "arm": "TeaCache-Safe", "psnr": 26.0, "mse": 0.0025, "lpips": 0.03, "total_request_s": 0.78, "e2e_speedup": 1.25, "mac_speedup": 1.33},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    out = summarize_v2_run_directory(tmp_path)
    matrix = json.loads(out["main_matrix_json"].read_text(encoding="utf-8"))
    md_matrix = out["main_matrix_md"].read_text(encoding="utf-8")
    tex_matrix = out["main_matrix_tex"].read_text(encoding="utf-8")

    t1 = matrix["tables"][0]["rows"]
    f_tc = next(r for r in t1 if r["model"] == "FLUX.2-klein-4B" and r["arm"] == "TeaCache-Safe")
    assert f_tc["n"] == 2
    for model_name, arm_name in STRUCTURALLY_NA_MODEL_ARMS:
        na_r = next(r for r in t1 if r["model"] == model_name and r["arm"] == arm_name)
        assert na_r.get("na") is True
        assert na_r["n"] == 0
        assert na_r["lpips_pass_05"] == "N/A"
    assert "| FLUX.2-klein-4B | Combined-Online+CacheDiT | Online | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |" in md_matrix
    assert "N/A & N/A & N/A" in tex_matrix


def test_qwen_within_sketch_bank_binding_and_h6q_cal_ortho(tmp_path: Path) -> None:
    from h20_suite import _worker_v2, run_h20_v2
    from h20_suite.h5_ortho_scaling_probe import load_qwen_ortho_cal
    from h20_suite.qwen_runtime import PerRefQwenSCARuntime

    assert "H6Q_cal_ortho" in _worker_v2.SHARD_SPECS
    assert "H6Q_cal_ortho" in run_h20_v2.V2_3_STAGE1_SHARDS

    ortho_file = tmp_path / "frozen_calibration_qwen_ortho.json"
    ortho_file.write_text(
        json.dumps(
            {
                "teacache_conservative": {"conservative_thresh": 0.055},
                "combined_cache_dit": {
                    "base": {"fn_blocks": 2, "bn_blocks": 1, "max_warmup_steps": 4, "max_continuous_cached_steps": 1},
                    "residual_diff_threshold": 0.041,
                },
            }
        ),
        encoding="utf-8",
    )
    base_cal = {
        "teacache": {"safe_thresh": 0.16},
        "cache_dit": {
            "base": {"fn_blocks": 2, "bn_blocks": 1, "max_warmup_steps": 4, "max_continuous_cached_steps": 3},
            "safe_thresh": 0.08,
        },
    }
    tc_thr, dc_comb, ortho_obj = load_qwen_ortho_cal({}, tmp_path / "H6Q_f36_ortho_a", base_cal)
    assert abs(tc_thr - 0.055) < 1e-6
    assert abs(dc_comb.residual_diff_threshold - 0.041) < 1e-6
    assert dc_comb.max_continuous_cached_steps == 1
    assert ortho_obj is not None

    # Verify PerRefQwenSCARuntime.generate binds capture_sketch_bank into online_observer.sketch_banks[0]
    src = inspect.getsource(PerRefQwenSCARuntime.generate)
    assert "online_observer.sketch_banks[0] = capture_sketch_bank" in src


def _make_tiny_omnigen2_toca_transformer(dim: int = 16) -> nn.Module:
    class _CountingAttn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.calls = 0
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, attention_mask: Any = None, image_rotary_emb: Any = None) -> torch.Tensor:
            self.calls += 1
            return self.proj(hidden_states)

    class _DummyNorm1(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.silu = nn.SiLU()
            self.linear = nn.Linear(d, 4 * d, bias=True)
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, emb: torch.Tensor):
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.linear(self.silu(emb)).chunk(4, dim=1)
            return self.norm(x) * (1 + scale_msa[:, None]), gate_msa, scale_mlp, gate_mlp

    class _DummyBlock(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.modulation = True
            self.norm1 = _DummyNorm1(d)
            self.attn = _CountingAttn(d)
            self.norm2 = nn.LayerNorm(d)
            self.ffn_norm1 = nn.LayerNorm(d)
            self.feed_forward = nn.Linear(d, d, bias=False)
            self.ffn_norm2 = nn.LayerNorm(d)

        def forward(self, hidden_states: torch.Tensor, attention_mask: Any, image_rotary_emb: Any, temb: torch.Tensor | None = None) -> torch.Tensor:
            assert temb is not None
            norm_hs, gate_msa, scale_mlp, gate_mlp = self.norm1(hidden_states, temb)
            attn_out = self.attn(hidden_states=norm_hs, encoder_hidden_states=norm_hs, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
            hs = hidden_states + gate_msa.unsqueeze(1).tanh() * self.norm2(attn_out)
            mlp_out = self.feed_forward(self.ffn_norm1(hs) * (1 + scale_mlp.unsqueeze(1)))
            return hs + gate_mlp.unsqueeze(1).tanh() * self.ffn_norm2(mlp_out)

    class _DummyOmniTr(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyBlock(d)])

        def forward(self, hidden_states: Any, timestep: torch.Tensor, text_hidden_states: torch.Tensor, freqs_cis: Any, text_attention_mask: torch.Tensor, ref_image_hidden_states: Any = None, attention_kwargs: Any = None, return_dict: bool = False):
            return self.layers[0](hidden_states, text_attention_mask, freqs_cis, text_hidden_states)

    return _DummyOmniTr(dim)


def test_omnigen2_toca_skips_attention_and_matches_summary() -> None:
    from h20_suite.omnigen2_runtime import install_omnigen2_toca

    torch.manual_seed(7)
    tr = _make_tiny_omnigen2_toca_transformer(dim=16)
    x = torch.randn(1, 10, 16)
    temb = torch.randn(1, 16)
    ref_full = tr(x, torch.tensor([0.0]), temb, None, torch.ones(1, 10))
    tr.layers[0].attn.calls = 0

    cfg = ToCaConfig(num_steps=4, num_layers=1, fresh_ratio=0.4, fresh_threshold=2)
    with install_omnigen2_toca(tr, None, cfg_spec=cfg, branches_per_step=1) as stats:
        out0 = tr(x, torch.tensor([0.0]), temb, None, torch.ones(1, 10))
        out1 = tr(x, torch.tensor([1.0]), temb, None, torch.ones(1, 10))
        out2 = tr(x, torch.tensor([2.0]), temb, None, torch.ones(1, 10))
        out3 = tr(x, torch.tensor([3.0]), temb, None, torch.ones(1, 10))

    assert torch.allclose(out0, ref_full, atol=1e-6)
    assert out1.shape == x.shape and out2.shape == x.shape and out3.shape == x.shape
    assert tr.layers[0].attn.calls == 3  # step 0 (full), step 2 (full), step 3 (last full); step 1 skipped attn!
    summ = stats.summary()
    assert summ["full_steps"] == 3 and summ["toca_steps"] == 1
    expected_spd = round(4.0 / (3.0 + 0.55 * summ["mean_fresh_ratio"]), 4)
    assert abs(summ["effective_mac_speedup"] - expected_spd) < 1e-4
    assert summ["effective_mac_speedup"] > 1.10


def test_omnigen2_toca_text_fresh_invariance() -> None:
    from h20_suite.omnigen2_runtime import install_omnigen2_toca

    torch.manual_seed(11)
    tr = _make_tiny_omnigen2_toca_transformer(dim=16)
    batch_sz, n_txt, seq_len, dim = 2, 4, 10, 16
    x0 = torch.randn(batch_sz, seq_len, dim)
    temb0 = torch.randn(batch_sz, dim)
    mask = torch.ones(batch_sz, n_txt, dtype=torch.long)

    # 1) fresh_threshold=1 is bit-for-bit exact vs unhooked forward
    refs = [
        tr(x0, torch.tensor([float(s)]), temb0, None, mask)
        for s in range(3)
    ]
    cfg_exact = ToCaConfig(num_steps=3, num_layers=1, fresh_ratio=0.0, fresh_threshold=1)
    with install_omnigen2_toca(tr, None, cfg_spec=cfg_exact, branches_per_step=1) as stats_exact:
        outs_exact = [
            tr(x0, torch.tensor([float(s)]), temb0, None, mask)
            for s in range(3)
        ]
    for o, r in zip(outs_exact, refs):
        assert torch.equal(o, r)
    assert stats_exact.full_steps == 3 and stats_exact.toca_steps == 0

    # 2) Cached step (fresh_threshold=2, step 1, fresh_ratio=0.0 -> 0 image tokens fresh):
    # text tokens [0:n_txt] stay fresh while image tokens [n_txt:] reuse cached FFN output
    blk = tr.layers[0]
    blk.attn.calls = 0
    ffn_input_shapes: list[tuple[int, ...]] = []
    ffn_outputs: list[torch.Tensor] = []

    def _ffn_spy(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        ffn_input_shapes.append(tuple(inp[0].shape))
        ffn_outputs.append(out.detach().clone())

    hook = blk.feed_forward.register_forward_hook(_ffn_spy)
    try:
        x1 = x0.clone()
        x1[:, :n_txt] = x0[:, :n_txt] + 0.75
        temb1 = temb0 + 0.25
        cfg_cached = ToCaConfig(num_steps=4, num_layers=1, fresh_ratio=0.0, fresh_threshold=2)
        with install_omnigen2_toca(tr, None, cfg_spec=cfg_cached, branches_per_step=1) as stats_cached:
            out0 = tr(x0, torch.tensor([0.0]), temb0, None, mask)
            out1 = tr(x1, torch.tensor([1.0]), temb1, None, mask)
    finally:
        hook.remove()

    assert out0.shape == x0.shape and out1.shape == x1.shape
    assert blk.attn.calls == 1  # step 0 full, step 1 cached (attn skipped)
    assert stats_cached.full_steps == 1 and stats_cached.toca_steps == 1
    assert ffn_input_shapes[0] == (batch_sz, seq_len, dim)
    assert ffn_input_shapes[1] == (batch_sz, n_txt, dim)
    assert ffn_input_shapes[1][0] * ffn_input_shapes[1][1] == batch_sz * n_txt

    # Verify image tokens [n_txt:] reused cached FFN output from step 0 while text tokens [:n_txt] used fresh FFN output
    with torch.no_grad():
        norm_hs0, gate_msa0, _, _ = blk.norm1(x0, temb0)
        attn0 = blk.attn(hidden_states=norm_hs0, encoder_hidden_states=norm_hs0, attention_mask=mask, image_rotary_emb=None)
        norm2_attn0 = blk.norm2(attn0)
        mlp_cache_step0 = blk.ffn_norm2(ffn_outputs[0])

        _, gate_msa1, _, gate_mlp1 = blk.norm1(x1, temb1)
        hs_mid1 = x1 + gate_msa1.unsqueeze(1).tanh() * norm2_attn0
        expected_img_out1 = hs_mid1[:, n_txt:] + gate_mlp1.unsqueeze(1).tanh() * mlp_cache_step0[:, n_txt:]
        stale_txt_out1 = hs_mid1[:, :n_txt] + gate_mlp1.unsqueeze(1).tanh() * mlp_cache_step0[:, :n_txt]

    assert torch.equal(out1[:, n_txt:], expected_img_out1)
    assert not torch.allclose(out1[:, :n_txt], stale_txt_out1)


def test_runtime_sketch_pool_stride_and_omnigen2_async_h2d_bf16_annotation() -> None:
    from typing import get_args, get_type_hints

    from h20_suite.flux2_runtime import run_flux2_request
    from h20_suite.qwen_runtime import PerRefQwenSCARuntime

    for fn in (run_flux2_request, PerRefQwenSCARuntime.generate, PerRefOmniGen2SCARuntime.generate):
        sig = inspect.signature(fn)
        assert "capture_sketch_pool_stride" in sig.parameters
        assert sig.parameters["capture_sketch_pool_stride"].default == 4

    hints = get_type_hints(PerRefOmniGen2SCARuntime.generate)
    assert "supply_mode" in hints
    assert "async_h2d_bf16" in get_args(hints["supply_mode"])


def test_save_comparison_grid_writes_pngs_and_json_serializable_meta(tmp_path: Path) -> None:
    from h20_suite.h7_supplementary_ablations import save_comparison_grid

    panels = [
        {"arm": "Native", "image": Image.new("RGB", (32, 32), (10, 20, 30)), "psnr": 999.0, "lpips": 0.0, "e2e_speedup": 1.0},
        {"arm": "Online-PerRef-FullSystem", "image": Image.new("RGB", (32, 32), (40, 50, 60)), "psnr": 31.2, "lpips": 0.025, "e2e_speedup": 1.42},
        {"arm": "Cross-WholeBundle", "image": Image.new("RGB", (32, 32), (70, 80, 90)), "psnr": 28.4, "lpips": 0.048, "e2e_speedup": 1.21},
    ]
    out_dir = tmp_path / "grids" / "case1"
    meta = save_comparison_grid(out_dir, case_id="case1", prompt="a tiny synthetic edit", panels=panels, thumb_size=48)

    for slug in ("native", "online-perref-fullsystem", "cross-wholebundle"):
        assert (out_dir / f"{slug}.png").is_file()
    assert (out_dir / "grid.png").is_file()
    assert Path(meta["grid_path"]) == out_dir / "grid.png"
    assert len(meta["panels"]) == 3
    encoded = json.dumps(meta)
    assert "grid.png" in encoded


def test_binomial_sign_test_p_exact_values() -> None:
    from scripts.summarize_h20_v2 import _binomial_sign_test_p

    p_10_0 = _binomial_sign_test_p(10, 0)
    assert p_10_0 is not None
    assert p_10_0 == pytest.approx(2.0 / 1024.0, abs=1e-12)
    assert _binomial_sign_test_p(5, 5) == pytest.approx(1.0, abs=1e-12)
    assert _binomial_sign_test_p(0, 0) is None


def test_summarize_v2_run_directory_generates_supplementary_tables(tmp_path: Path) -> None:
    def _dump(sid: str, payload: dict[str, Any]) -> None:
        sd = tmp_path / sid
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "result.json").write_text(json.dumps({"shard": sid, "status": "ok", **payload}), encoding="utf-8")

    def _ci(m: float, lo: float | None = None, hi: float | None = None) -> dict[str, float]:
        return {"mean": m, "ci_low": m - 0.002 if lo is None else lo, "ci_high": m + 0.002 if hi is None else hi}

    def _summary_arm(arm: str, lp: float, spd: float, mac: float = 1.35) -> dict[str, Any]:
        return {
            "arm": arm,
            "n": 4,
            "mse_psnr": 999.0 if arm == "Native" else 31.2,
            "finite_psnr": None if arm == "Native" else 31.2,
            "exact_match_rate": 1.0 if arm == "Native" else 0.0,
            "lpips_ci": _ci(lp),
            "lpips_pass_05": "4/4",
            "mac_speedup_mean": mac,
            "e2e_speedup_ci": _ci(spd, spd - 0.05, spd + 0.05),
            "fallback_rate": 0.0,
            "fallback_pct": 0.0,
        }

    def _final_row(eid: str, cid: str, arm: str, lp: float, spd: float, mac: float) -> dict[str, Any]:
        return {
            "eval_id": eid,
            "case_id": cid,
            "category": "multi_object",
            "k_refs": 2,
            "round_idx": 1 if eid.endswith("_r1") else 2,
            "arm": arm,
            "psnr": 999.0 if arm == "Native" else 31.5,
            "mse": 0.0 if arm == "Native" else 0.0007,
            "exact_match": arm == "Native",
            "lpips": lp,
            "e2e_speedup": spd,
            "mac_speedup": mac,
            "delta_clip_t": 0.0 if arm == "Native" else -0.001,
            "delta_mean_ref_clip_i": 0.0 if arm == "Native" else -0.002,
            "delta_min_ref_clip_i": 0.0 if arm == "Native" else -0.003,
            "fallback_mode": "none",
        }

    _dump(
        "H0",
        {
            "audit1_fair_timing": [
                {"model": "qwen-2509", "resolution": 512, "arm": "Native", "denoise_s": 1.0, "total_request_s": 1.2, "resident_preload_s": 0.0, "overhead_vs_uninst_ms": 0.4},
            ],
            "audit2_int8_transfer": [
                {"model": "qwen-2509", "resolution": 512, "arm": "AsyncPackedINT8", "denoise_s": 0.8, "total_request_s": 0.9, "h2d_mib": 32.0, "n_dma_calls": 1, "cpu_stage_ms": 0.5, "dma_launch_ms": 0.1, "wait_event_ms": 0.2, "lpips_to_native": 0.015},
            ],
            "audit3_online_parity": [
                {"model": "qwen-2509", "resolution": 512, "reuse_refs": [1], "fallback_mode": "none", "total_probe_ms": 1.1, "psnr_live_vs_static": 45.0, "exact_rgb_match": True, "passed": True},
            ],
        },
    )
    _dump(
        "H1Q",
        {
            "n_cases": 2,
            "n_eval_points": 4,
            "scorecard": {"sensitive_ref_top1_acc": 1.0, "sensitive_ref_top1_counts": "2/2"},
            "arm_summary": [_summary_arm("Native", 0.0, 1.0, 1.0), _summary_arm("Online-PerRef", 0.021, 1.38, 1.45)],
            "val12": {"rows": [_final_row("v1_r1", "v1", "Online-PerRef-FullSystem", 0.021, 1.38, 1.45)]},
        },
    )
    _dump(
        "H1F",
        {
            "n_cases": 2,
            "n_eval_points": 4,
            "scorecard": {"sensitive_ref_top1_acc": 0.9, "sensitive_ref_top1_counts": "9/10"},
            "arm_summary": [_summary_arm("Native", 0.0, 1.0, 1.0), _summary_arm("Online-PerRef", 0.024, 1.31, 1.40)],
            "val12": {"rows": [_final_row("v1_r1", "v1", "Online-PerRef-FullSystem", 0.024, 1.31, 1.40)]},
        },
    )
    _dump(
        "H2Q",
        {
            "s12_sessions": [{"case_id": "s1", "resolution": 512, "k_refs": 2, "rounds": 5, "arm": "Online-PerRef-FullSystem", "bank_mib": 42.0, "cum_total_s": 10.0, "amortized_speedup": 1.45, "break_even_round": 1, "mean_lpips": 0.021, "worst_lpips": 0.029, "fallback_rate": 0.0}],
            "s3_swap": [{"swap_id": "sw1", "direction": "A->B", "arm": "Online-PerRef-FullSystem", "reuse_refs": [0], "fallback_mode": "none", "psnr": 31.4, "lpips": 0.022, "ghost_dclip": 0.001, "e2e_speedup": 1.32}],
            "s4_dynamic": [{"op": "add_ref", "arm": "Online-PerRef-FullSystem", "reuse_refs": [0], "fallback_mode": "none", "psnr": 31.8, "lpips": 0.020, "ghost_b_dclip": 0.001, "e2e_speedup": 1.28}],
            "r10_pool": [{"case_id": "p1", "rounds": 10, "arm": "CleanAnchorPool", "cum_total_s": 18.0, "amortized_speedup": 1.62, "mean_lpips": 0.025, "worst_lpips": 0.036, "anchor_promotions": 1}],
        },
    )
    _dump(
        "H2F",
        {
            "s12_sessions": [{"case_id": "s1", "resolution": 512, "k_refs": 2, "rounds": 5, "arm": "Online-PerRef-FullSystem", "bank_mib": 24.0, "cum_total_s": 4.0, "amortized_speedup": 1.35, "break_even_round": 1, "mean_lpips": 0.026, "worst_lpips": 0.033, "fallback_rate": 0.0}],
            "s3_swap": [],
            "s4_dynamic": [],
            "r10_pool": [],
        },
    )
    q_f36_rows = [
        _final_row("c1_r1", "c1", "Native", 0.0, 1.0, 1.0),
        _final_row("c1_r1", "c1", "Online-PerRef-AsyncPackedINT8", 0.020, 1.45, 1.50),
        _final_row("c1_r1", "c1", "Cross-WholeBundle", 0.045, 1.15, 1.20),
        _final_row("c1_r2", "c1", "Online-PerRef-AsyncPackedINT8", 0.022, 1.48, 1.52),
        _final_row("c1_r2", "c1", "Cross-WholeBundle", 0.048, 1.18, 1.22),
    ]
    _dump("H3FQ_a", {"rows": q_f36_rows})
    _dump(
        "H3FF",
        {
            "n_cases": 1,
            "n_eval_points": 2,
            "rows": [
                _final_row("c1_r1", "c1", "Native", 0.0, 1.0, 1.0),
                _final_row("c1_r1", "c1", "Online-PerRef-AsyncPackedINT8", 0.023, 1.33, 1.40),
                _final_row("c1_r1", "c1", "Cross-WholeBundle", 0.052, 1.12, 1.18),
                _final_row("c1_r2", "c1", "Online-PerRef-AsyncPackedINT8", 0.025, 1.35, 1.41),
                _final_row("c1_r2", "c1", "Cross-WholeBundle", 0.054, 1.14, 1.19),
            ],
            "arm_summary": [_summary_arm("Native", 0.0, 1.0, 1.0), _summary_arm("Online-PerRef-AsyncPackedINT8", 0.024, 1.34, 1.405)],
        },
    )
    _dump(
        "H6O_val",
        {
            "val12": {
                "rows": [_final_row("v1_r1", "v1", "Strong-Within-PerRef", 0.032, 1.18, 1.22)],
                "arm_summary": [_summary_arm("Strong-Within-PerRef", 0.032, 1.18, 1.22)],
            },
            "r5_sessions": [],
        },
    )
    _dump(
        "H6O_f36_a",
        {
            "rows": [
                _final_row("c1_r1", "c1", "Online-PerRef-FullSystem", 0.021, 1.41, 1.48),
                _final_row("c1_r1", "c1", "Cross-WholeBundle", 0.044, 1.16, 1.21),
                _final_row("c1_r2", "c1", "Online-PerRef-FullSystem", 0.022, 1.43, 1.49),
                _final_row("c1_r2", "c1", "Cross-WholeBundle", 0.046, 1.17, 1.22),
            ]
        },
    )
    _dump(
        "H6Q_scale_all",
        {
            "rows": [
                {"model": "qwen-2509", "case_id": "sc1", "resolution": 512, "k_refs": 2, "arm": "Online-PerRef-FullSystem", "psnr": 31.2, "mse": 0.00075, "lpips": 0.021, "e2e_speedup": 1.40, "mac_speedup": 1.45, "bank_bf16_mib": 128.0, "bank_int8_mib": 64.0, "h2d_mib": 32.0, "peak_vram_mib": 24000.0},
            ]
        },
    )
    _dump(
        "H6F_scale_all",
        {
            "rows": [
                {"model": "flux2-klein-4b", "case_id": "sc1", "resolution": 512, "k_refs": 2, "arm": "Online-PerRef-FullSystem", "psnr": 30.8, "mse": 0.00083, "lpips": 0.024, "e2e_speedup": 1.32, "mac_speedup": 1.39, "bank_bf16_mib": 96.0, "bank_int8_mib": 48.0, "h2d_mib": 24.0, "peak_vram_mib": 16000.0},
            ]
        },
    )
    _dump(
        "H6O_scale",
        {
            "rows": [
                {"model": "omnigen2", "case_id": "sc1", "resolution": 1024, "k_refs": 4, "arm": "Online-PerRef-FullSystem", "psnr": 31.6, "mse": 0.00069, "lpips": 0.020, "e2e_speedup": 1.55, "mac_speedup": 1.62, "bank_bf16_mib": 200.0, "bank_int8_mib": 100.0, "h2d_mib": 50.0, "peak_vram_mib": 22000.0},
            ]
        },
    )
    _dump(
        "H7O_audit",
        {
            "audit1_fair_timing": [
                {"model": "omnigen2", "resolution": 512, "arm": "Native", "denoise_s": 1.1, "total_request_s": 1.3, "overhead_vs_uninst_ms": 0.3},
            ],
            "audit2_int8_transfer": [
                {"model": "omnigen2", "resolution": 512, "arm": "AsyncPackedINT8", "denoise_s": 0.9, "total_request_s": 1.0, "h2d_mib": 28.0, "n_dma_calls": 1, "wait_event_ms": 0.2, "lpips_to_native": 0.016},
            ],
            "audit3_online_parity": [
                {"model": "omnigen2", "resolution": 512, "reuse_refs": [0], "fallback_mode": "none", "total_probe_ms": 0.9, "psnr_live_vs_static": 46.0, "exact_rgb_match": True, "passed": True},
            ],
        },
    )
    _dump(
        "H7O_lifecycle",
        {
            "s12_sessions": [{"case_id": "o1", "resolution": 512, "k_refs": 2, "rounds": 5, "arm": "Online-PerRef-FullSystem", "amortized_speedup": 1.44, "mean_lpips": 0.021, "break_even_round": 1, "fallback_rate": 0.0}],
            "s3_swap": [],
            "s4_dynamic": [],
            "r10_pool": [],
        },
    )

    def _ablation_payload(model: str, *, include_selector: bool = False) -> dict[str, Any]:
        obj: dict[str, Any] = {
            "model": model,
            "component_ladder": [{}],
            "sensitivity": [{}],
            "pareto": [{}],
            "multiseed": [{}],
            "ladder_summary": [
                {"model": model, "arm": "FullSystem", "n": 4, "mse_psnr": 31.2, "lpips_ci": _ci(0.021), "lpips_pass_05": "4/4", "mac_speedup_mean": 1.42, "e2e_speedup_ci": _ci(1.36, 1.31, 1.41), "fallback_pct": 0.0},
            ],
            "sensitivity_summary": [
                {"model": model, "axis": "tau_reuse", "setting": "0.18", "n": 4, "lpips_ci": _ci(0.022), "mac_speedup_mean": 1.40, "e2e_speedup_ci": _ci(1.34, 1.29, 1.39), "fallback_pct": 0.0},
            ],
            "pareto_summary": [
                {"model": model, "family": "SCA", "operating_point": "Safe", "n": 4, "mse_psnr": 31.2, "lpips_ci": _ci(0.021), "lpips_pass_05": "4/4", "mac_speedup_mean": 1.42, "e2e_speedup_ci": _ci(1.36, 1.31, 1.41)},
            ],
            "multiseed_summary": [
                {"model": model, "arm": "Online-PerRef-FullSystem", "n_cases": 2, "n_seeds": 4, "lpips_mean": 0.021, "lpips_std": 0.001, "e2e_speedup_mean": 1.36, "e2e_speedup_std": 0.02, "mac_speedup_mean": 1.42, "fallback_pct": 0.0, "decision_agreement_rate": 1.0},
            ],
            "visual_grids": [
                {"case_id": "g1", "panels": [{"arm": "Native"}], "grid_path": str(tmp_path / "grids" / "g1" / "grid.png")},
            ],
        }
        if include_selector:
            # Deliberately omit Strong-Within-PerRef so Table S6 merges it from H6O_val
            obj["selector_scorecard"] = {"sensitive_ref_top1_acc": 0.95, "sensitive_ref_top1_counts": "19/20"}
            obj["selector_arm_summary"] = [_summary_arm("Online-PerRef", 0.020, 1.40, 1.46)]
        return obj

    _dump("H7Q_ablation", _ablation_payload("qwen-2509"))
    _dump("H7F_ablation", _ablation_payload("flux2-klein-4b"))
    _dump("H7O_ablation", _ablation_payload("omnigen2", include_selector=True))

    out = summarize_v2_run_directory(tmp_path)
    for key in ("supplementary_json", "supplementary_md", "supplementary_tex"):
        assert out[key].is_file()

    supp = json.loads(out["supplementary_json"].read_text(encoding="utf-8"))
    expected_keys = [
        "S1_final36_breakdown",
        "S2_paired_significance",
        "S3_system_audit",
        "S4_dynamic_lifecycle",
        "S5_component_ladder",
        "S6_selector_and_sensitivity",
        "S7_pareto_frontier",
        "S8_multiseed_stability",
        "S9_memory_footprint",
    ]
    for k in expected_keys:
        assert k in supp["tables"]

    # Table S2 has sign-test p-value cells (columns 5 and 8)
    s2_rows = supp["tables"]["S2_paired_significance"]["rows"]
    assert len(s2_rows) >= 1
    assert any(r[5] not in ("—", None, "") and r[8] not in ("—", None, "") for r in s2_rows)

    # Table S6 merges H6O_val's Strong-Within-PerRef for OmniGen2
    s6_rows = supp["tables"]["S6_selector_and_sensitivity"]["rows"]
    assert any(r[0] == "omnigen2" and r[1] == "Scorecard" and r[2] == "Strong-Within-PerRef" for r in s6_rows)

    # Table S9 computes compression ratio (bf16 / int8)
    s9_rows = supp["tables"]["S9_memory_footprint"]["rows"]
    assert len(s9_rows) == 3
    assert all(r[5] == "2.00x" for r in s9_rows)


def test_run_h20_v2_dry_run_all_39_shards_orders_h7_and_omnigen2_first(capsys: pytest.CaptureFixture[str]) -> None:
    from h20_suite import run_h20_v2

    all_39_shards = [
        *run_h20_v2.ALL_V2_SHARDS,
        *run_h20_v2.ALL_V2_1_SHARDS,
        *run_h20_v2.V2_2_PROBE_SHARDS,
        *run_h20_v2.ALL_V2_3_SHARDS,
        *run_h20_v2.V2_4_SUPP_SHARDS,
    ]
    assert len(all_39_shards) == 39

    rc = run_h20_v2.main(["--dry-run", "--shards", *all_39_shards])
    assert rc == 0

    captured = capsys.readouterr()
    plan = json.loads(captured.out)
    s2_todo = plan["stage2_todo"]
    for h7_sid in run_h20_v2.V2_4_SUPP_SHARDS:
        assert h7_sid in s2_todo

    idx = {sid: i for i, sid in enumerate(s2_todo)}
    assert idx["H6O_f36_a"] < idx["H7F_ablation"]
    assert idx["H6O_f36_a"] < idx["H4DF"]
    assert idx["H7O_ablation"] < idx["H7F_ablation"]
    assert idx["H7O_ablation"] < idx["H4DF"]
