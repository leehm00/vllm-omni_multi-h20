# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for vllm-omni_multi-h20 assets, env_paths, INT8/Triton, Qwen/FLUX.2 synthetic hooks & summarizer."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import torch
import torch.nn as nn

from h20_suite.common import load_multiref_bundle, load_waterfall_bundle
from h20_suite.contract import SCARefPlan, SessionPlan, compact_active_indices, make_static_plan
from h20_suite.env_paths import REPO_ROOT, select_idle_gpus, verify_assets
from h20_suite.flux2_runtime import Flux2PreRopeStepBank, SCADualAttnProcessor, SCASingleAttnProcessor, StepExecutionContext, _run_transformer_step, install_sca_processors, restore_sca_processors
from h20_suite.fused_int8_rope import (
    BoundedPinnedRingBuffer,
    LastReaderSlotPool,
    apply_rope_pytorch_ref,
    encode_pre_rope_grouped_int8,
    freqs_cis_to_cos_sin,
    triton_bf16_rope_k_and_v_scatter,
    triton_int8_dequant_rope_k_and_v_scatter,
)
from h20_suite.metrics import compute_image_metrics, tensor_parity
from h20_suite.s7_longterm_roadmap import remap_prerope_bank_refs, run_calibrated_multitenant_sim
from h20_suite.qwen_runtime import (
    PreRopeQwenKVBank,
    QwenZeroDriftFrontendCache,
    _QwenPreRoPECaptureProcessor,
    _QwenRunCtx,
    _per_ref_block_forward_sca,
    build_qwen_schedule,
    build_qwen_swap_schedule,
    install_vit_cache_hook,
)


def test_assets_integrity_and_holdout_disjointness() -> None:
    res = verify_assets()
    assert res["bundles"]["multiref_dev6"]["cases"] == 6
    assert res["bundles"]["multiref_holdout12"]["cases"] == 12
    assert res["bundles"]["waterfall_k1_4"]["cases"] == 4

    dev6 = json.loads((REPO_ROOT / "assets/multiref_dev6/REGISTRATION.json").read_text())
    wf = json.loads((REPO_ROOT / "assets/waterfall_k1_4/REGISTRATION.json").read_text())
    ho = json.loads((REPO_ROOT / "assets/multiref_holdout12/REGISTRATION.json").read_text())

    dev_keys = {c["key"] for c in dev6["cases"]}
    dev_shas = {img["original_rgb_sha256"] for c in dev6["cases"] for img in c["images"]}
    for c in wf["cases"]:
        dev_keys.update(c["metadata"]["source_keys"])
        dev_shas.update(img["original_rgb_sha256"] for img in c["images"])
    for sp in wf["swap_pairs"]:
        for key in ("head_source_key", "tail_source_key"):
            if sp.get(key):
                dev_keys.add(sp[key])
        for nkey in ("A", "B", "C", "A_prime", "B_prime", "C_prime"):
            if nkey in sp and isinstance(sp[nkey], dict):
                dev_shas.add(sp[nkey]["original_rgb_sha256"])

    ho_keys = {c["key"] for c in ho["cases"]}
    ho_shas = {img["original_rgb_sha256"] for c in ho["cases"] for img in c["images"]}
    assert ho_keys.isdisjoint(dev_keys)
    assert ho_shas.isdisjoint(dev_shas)
    assert len(load_multiref_bundle("multiref_holdout12")["cases"]) == 12
    assert len(load_waterfall_bundle()["swap_pairs"]) == 2

    from PIL import Image

    img0 = Image.new("RGB", (8, 8), color=(12, 34, 56))
    img1 = Image.new("RGB", (8, 8), color=(12, 34, 57))
    m_same = compute_image_metrics(img0, img0)
    m_diff = compute_image_metrics(img0, img1)
    assert m_same["exact_rgb_match"] is True and m_same["ref_rgb_sha256"] == m_same["cand_rgb_sha256"]
    assert m_diff["exact_rgb_match"] is False and m_diff["ref_rgb_sha256"] != m_diff["cand_rgb_sha256"]


def test_select_idle_gpus_and_contract() -> None:
    inv = [
        {"index": 0, "name": "H20", "uuid": "GPU-00000000-0000-0000-0000-000000000000", "memory_used_mib": 10},
        {"index": 1, "name": "H20", "uuid": "GPU-11111111-1111-1111-1111-111111111111", "memory_used_mib": 8000},
        {"index": 2, "name": "H20", "uuid": "GPU-22222222-2222-2222-2222-222222222222", "memory_used_mib": 20},
    ]
    assert select_idle_gpus("auto", max_used_mib=1024, gpus_inventory=inv, env={}) == [0, 2]
    assert select_idle_gpus("auto", max_used_mib=1024, gpus_inventory=inv, env={"CUDA_VISIBLE_DEVICES": "2"}) == [2]

    sp = SessionPlan(session_id="s", ref_plans=[make_static_plan("ref0", 4, ref_idx=0, reuse_steps=[2, 3])])
    assert sp.ref_plans[0].should_reuse(2, 5)
    assert not sp.ref_plans[0].should_reuse(0, 5)
    mask = torch.tensor([True, False, True, False] * 5, dtype=torch.bool)
    idx = compact_active_indices(mask, block_align=16)
    assert len(idx) == 16


def test_int8_rope_ring_and_last_reader_cpu() -> None:
    torch.manual_seed(0)
    k = torch.randn((1, 32, 4, 64), dtype=torch.bfloat16)
    v = torch.randn((1, 32, 4, 64), dtype=torch.bfloat16)
    ang = torch.randn((32, 32), dtype=torch.float32)
    freqs = torch.polar(torch.ones_like(ang), ang)
    cos, sin = freqs_cis_to_cos_sin(freqs)

    packed = encode_pre_rope_grouped_int8(k, v, layout="qwen", group_size=32)
    pool = LastReaderSlotPool((1, 32, 4, 64), n_slots=2, dtype=torch.bfloat16, device="cpu")
    ring = BoundedPinnedRingBuffer(max_tokens=32, heads=4, head_dim=64, mode="int8", group_size=32, n_slots=4, device="cpu")
    ring.prefetch((0, 0, 0), packed)
    _, dev_p = ring.wait_ready((0, 0, 0))
    sid = pool.acquire((0, 0), reader_count=1)
    kb, vb = pool.get_buffers(sid)
    triton_int8_dequant_rope_k_and_v_scatter(
        dev_p.k_int8, dev_p.k_scale, dev_p.v_int8, dev_p.v_scale, cos, sin, kb, vb, layout="qwen", group_size=32, use_triton=False
    )
    k_ref = apply_rope_pytorch_ref(k.float(), cos, sin, layout="qwen").to(torch.bfloat16)
    assert torch.nn.functional.cosine_similarity(kb.float().reshape(1, -1), k_ref.float().reshape(1, -1)).item() > 0.999
    pool.release_reader(sid)
    ring.release((0, 0, 0))
    assert pool.total_reclamations == 1


def test_qwen_schedules_vit_hook_and_synthetic_sca() -> None:
    s_swap = build_qwen_swap_schedule(2, unchanged_refs=(0,), recompute_layers=[0, 1], reuse_start=14)
    assert s_swap.fresh_refs_for_call(14 * 2, layer_idx=0) == (0, 1)
    assert s_swap.fresh_refs_for_call(14 * 2, layer_idx=5) == (1,)
    assert s_swap.cached_refs_for_call(14 * 2, layer_idx=5) == ((0, "cross", 28),)

    s_ret = build_qwen_schedule("Native", 3, retire_steps_by_ref={2: 21})
    assert s_ret.retired_refs_for_call(21 * 2) == frozenset({2})
    assert s_ret.active_kv_refs_for_call(21 * 2) == (0, 1)

    class _DummyVisual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

        def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor | None = None) -> torch.Tensor:
            return self.proj(hidden_states)

    vis = _DummyVisual()
    fe = QwenZeroDriftFrontendCache()
    hs = torch.randn(5, 8)
    thw = torch.tensor([[1, 2, 1], [1, 3, 1]], dtype=torch.long)
    out_ref = vis(hs, grid_thw=thw)
    with install_vit_cache_hook(vis, fe, active_image_hashes=["hA", "hB"], populate=True):
        out_pop = vis(hs, grid_thw=thw)
    with install_vit_cache_hook(vis, fe, active_image_hashes=["hA", "hB_new"], populate=False):
        out_hit = vis(hs, grid_thw=thw)
    assert tensor_parity(out_ref, out_pop)["max_abs_diff"] == 0.0
    assert tensor_parity(out_ref, out_hit)["max_abs_diff"] == 0.0
    assert fe.vit_hits == 1 and fe.vit_misses == 3


def test_flux2_synthetic_late23_capture_and_reuse() -> None:
    torch.manual_seed(7)
    d, h, hd = 32, 2, 16

    class _FakeAttn(nn.Module):
        def __init__(self, is_dual: bool) -> None:
            from diffusers.models.transformers.transformer_flux2 import Flux2AttnProcessor, Flux2ParallelSelfAttnProcessor

            super().__init__()
            self.heads = h
            self.inner_dim = d
            self.mlp_hidden_dim = d
            self.mlp_mult_factor = 1
            self.fused_projections = False
            if is_dual:
                self.to_q = nn.Linear(d, d, bias=False)
                self.to_k = nn.Linear(d, d, bias=False)
                self.to_v = nn.Linear(d, d, bias=False)
                self.norm_q = nn.LayerNorm(hd)
                self.norm_k = nn.LayerNorm(hd)
                self.added_kv_proj_dim = d
                self.add_q_proj = nn.Linear(d, d, bias=False)
                self.add_k_proj = nn.Linear(d, d, bias=False)
                self.add_v_proj = nn.Linear(d, d, bias=False)
                self.norm_added_q = nn.LayerNorm(hd)
                self.norm_added_k = nn.LayerNorm(hd)
                self.to_add_out = nn.Linear(d, d, bias=False)
                self.to_out = nn.ModuleList([nn.Linear(d, d, bias=False), nn.Identity()])
                self.processor = Flux2AttnProcessor()
            else:
                self.to_qkv_mlp_proj = nn.Linear(d, 4 * d, bias=False)
                self.norm_q = nn.LayerNorm(hd)
                self.norm_k = nn.LayerNorm(hd)
                self.mlp_act_fn = nn.GELU()
                self.to_out = nn.Linear(2 * d, d, bias=False)
                self.processor = Flux2ParallelSelfAttnProcessor()

    class _FakeDualBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _FakeAttn(is_dual=True)

        def forward(self, hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt, image_rotary_emb):
            hs, enc = self.attn.processor(self.attn, hidden_states, encoder_hidden_states, None, image_rotary_emb)
            return enc + encoder_hidden_states, hs + hidden_states

    class _FakeSingleBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _FakeAttn(is_dual=False)

        def forward(self, hidden_states, encoder_hidden_states, temb_mod, image_rotary_emb):
            out = self.attn.processor(self.attn, hidden_states, None, image_rotary_emb)
            return hidden_states + out

    class _FakePosEmbed(nn.Module):
        def forward(self, ids: torch.Tensor):
            s = ids.shape[0]
            ang = torch.linspace(0.0, 1.0, s).unsqueeze(-1).repeat(1, hd // 2)
            c = torch.cos(ang).repeat_interleave(2, dim=-1).to(torch.float64)
            sn = torch.sin(ang).repeat_interleave(2, dim=-1).to(torch.float64)
            return c, sn

    class _FakeTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dtype = torch.float32
            self.transformer_blocks = nn.ModuleList([_FakeDualBlock()])
            self.single_transformer_blocks = nn.ModuleList([_FakeSingleBlock()])
            self.pos_embed = _FakePosEmbed()
            self.x_embedder = nn.Identity()
            self.context_embedder = nn.Identity()
            self.norm_out = lambda x, _t: x
            self.proj_out = nn.Identity()
            self.time_guidance_embed = lambda ts, g: ts
            self.double_stream_modulation_img = lambda t: t
            self.double_stream_modulation_txt = lambda t: t
            self.single_stream_modulation = lambda t: t

    tr = _FakeTransformer()
    dual_p, single_p, orig_d, orig_s = install_sca_processors(tr)
    try:
        noisy = torch.randn(1, 4, d)
        lat_ids = torch.zeros(1, 4, 4, dtype=torch.long)
        ref0 = torch.randn(1, 4, d)
        ref1 = torch.randn(1, 4, d)
        id0 = torch.ones(1, 4, 4, dtype=torch.long)
        id1 = torch.full((1, 4, 4), 2, dtype=torch.long)
        txt = torch.randn(1, 3, d)
        txt_ids = torch.zeros(1, 3, 4, dtype=torch.long)

        rot_nat = {0: tr.pos_embed(id0[0]), 1: tr.pos_embed(id1[0])}
        rot_f32 = {k: (v[0].float().contiguous(), v[1].float().contiguous()) for k, v in rot_nat.items()}
        bank = Flux2PreRopeStepBank(payload_dtype="bf16", pin_memory=False)
        plans_cap = {0: SCARefPlan(ref_idx=0), 1: SCARefPlan(ref_idx=1)}
        out_nat, _ = _run_transformer_step(
            tr, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[ref0, ref1], ref_ids_list=[id0, id1],
            ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
            timestep=torch.tensor([0.5]), step_idx=2, plans=plans_cap, cross_bank=None, within_kv_by_ref={},
            capture_refs={0, 1}, within_capture_refs=set(), capture_bank=bank, capture_stream=None,
            supply_mode="native", resident_gpu_bank={}, ring_buf=None, slot_pool=None, use_triton=False,
            dual_procs=dual_p, single_procs=single_p,
        )
        assert len(bank.entries) == 4  # 2 layers x 2 refs

        plans_reuse = {0: SCARefPlan(ref_idx=0, reuse_steps=(2,), source_round=0), 1: SCARefPlan(ref_idx=1, reuse_steps=(2,), source_round=0)}
        pool = LastReaderSlotPool((1, 15, h, hd), n_slots=2, dtype=torch.float32, device="cpu")
        out_re, meta_re = _run_transformer_step(
            tr, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[ref0, ref1], ref_ids_list=[id0, id1],
            ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
            timestep=torch.tensor([0.5]), step_idx=2, plans=plans_reuse, cross_bank=bank, within_kv_by_ref={},
            capture_refs=set(), within_capture_refs=set(), capture_bank=None, capture_stream=None,
            supply_mode="resident", resident_gpu_bank=dict(bank.entries), ring_buf=None, slot_pool=pool, use_triton=False,
            dual_procs=dual_p, single_procs=single_p, measure_noisy_to_ref_attn=True,
        )
        assert meta_re["attn_mass_records"]
        # Partial recompute_layers (layer 0 fresh, layer 1 cached) should NOT duplicate ref tokens
        plans_partial = {0: SCARefPlan(ref_idx=0, reuse_steps=(2,), recompute_layers=(0,), source_round=0), 1: SCARefPlan(ref_idx=1, reuse_steps=(), source_round=0)}
        out_part, _ = _run_transformer_step(
            tr, noisy_latents=noisy, latent_ids=lat_ids, ref_latents_list=[ref0, ref1], ref_ids_list=[id0, id1],
            ref_rotary_native=rot_nat, ref_rotary_f32=rot_f32, prompt_embeds=txt, text_ids=txt_ids,
            timestep=torch.tensor([0.5]), step_idx=2, plans=plans_partial, cross_bank=bank, within_kv_by_ref={},
            capture_refs=set(), within_capture_refs=set(), capture_bank=None, capture_stream=None,
            supply_mode="native", resident_gpu_bank={}, ring_buf=None, slot_pool=None, use_triton=False,
            dual_procs=dual_p, single_procs=single_p,
        )
        assert out_part.shape == out_nat.shape == out_re.shape
    finally:
        restore_sca_processors(tr, orig_d, orig_s)


def test_summarizer(tmp_path: Path) -> None:
    (tmp_path / "RUN_PLAN.json").write_text(json.dumps({"host": "h20-node", "mode": "formal"}))
    (tmp_path / "S0").mkdir()
    (tmp_path / "S0" / "result.json").write_text(json.dumps({
        "shard": "S0", "status": "ok", "mode": "formal", "wall_seconds": 12.3,
        "gpu": {"gpu_index": 0, "name": "NVIDIA H20", "uuid": "GPU-test"},
        "pinned_h2d_256mb_gbps": 24.5, "paged_h2d_256mb_gbps": 12.1,
        "rope_parity": {"qwen_max_abs_diff": 0.0, "passed": True},
        "microbenchmark": [{"res": 512, "k_refs": 3, "bf16_naive_ms": 1.0, "int8_fused_triton_ms": 0.2, "total_vs_naive": 5.0}],
        "last_reader_vram": [{"model": "qwen", "res": 512, "k_refs": 3, "streaming_reduction": 30.0}],
    }))
    spec = importlib.util.spec_from_file_location("summarize_h20_run", REPO_ROOT / "scripts/summarize_h20_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.summarize_run_directory(tmp_path)
    assert Path(out["summary_md"]).is_file()
    assert "NVIDIA H20" in Path(out["summary_md"]).read_text()


def test_s7_remapping_and_multitenant_simulator() -> None:
    bank = Flux2PreRopeStepBank(payload_dtype="bf16", pin_memory=False)
    for k in (0, 1, 2):
        bank.entries[(2, 0, k)] = (torch.zeros(1, 4, 2, 16), torch.ones(1, 4, 2, 16))
        bank.ref_tokens_by_k[k] = 4
    remapped = remap_prerope_bank_refs(bank, {0: 0, 2: 1})
    assert (2, 0, 0) in remapped.entries and (2, 0, 1) in remapped.entries and (2, 0, 2) not in remapped.entries

    sim = run_calibrated_multitenant_sim(
        native_req_s=1.65,
        frontend_save_s=0.08,
        per_ref_compute_save_s=0.14,
        per_ref_kv_bytes=128 * 1024 * 1024,
        step_deadline_s=0.22,
        sweep_n_tenants=(8,),
        sweep_rounds=(5,),
        sweep_bw_gbps=(1.0, 4.0),
        sweep_ram_gib=(16,),
        sweep_s5_share=(0.3,),
    )
    assert len(sim) == 10
    by_pol = {(r["bw_gbps"], r["policy"]): r for r in sim}
    assert by_pol[(4.0, "SCA_Knapsack_ValueDensity")]["throughput_req_s"] > by_pol[(4.0, "Native")]["throughput_req_s"]


def test_qwen_vit_hook_transformers_v5_model_output() -> None:
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    torch.manual_seed(11)

    class _DummyVisualV5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.raw_proj = nn.Linear(8, 8, bias=False)
            self.merger = nn.Linear(32, 16, bias=False)
            self.calls = 0

        def forward(
            self,
            hidden_states: torch.Tensor,
            grid_thw: torch.Tensor | None = None,
            return_dict: bool = True,
            output_hidden_states: bool = False,
        ):
            self.calls += 1
            raw_out = self.raw_proj(hidden_states)
            assert grid_thw is not None
            counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
            merged_parts = []
            cur = 0
            for c in counts:
                seg = raw_out[cur : cur + int(c)].reshape(-1, 4 * 8)
                merged_parts.append(self.merger(seg))
                cur += int(c)
            pooler = torch.cat(merged_parts, dim=0)
            hs_tuple = (raw_out, raw_out * 0.5) if output_hidden_states else None
            if not return_dict:
                return (raw_out, pooler, hs_tuple) if output_hidden_states else (raw_out, pooler)
            return BaseModelOutputWithPooling(
                last_hidden_state=raw_out,
                pooler_output=pooler,
                hidden_states=hs_tuple,
            )

    vis = _DummyVisualV5()
    fe = QwenZeroDriftFrontendCache()
    thw = torch.tensor([[1, 2, 4], [1, 2, 6]], dtype=torch.long)  # raw: 8 + 12 = 20; merged(//4): 2 + 3 = 5
    hs = torch.randn(20, 8)
    split_sizes = (thw.prod(-1) // 4).tolist()

    ref_out = vis(hs, grid_thw=thw, return_dict=True)
    assert isinstance(ref_out, BaseModelOutputWithPooling)
    ref_splits = torch.split(ref_out.pooler_output, split_sizes)

    # 1. Populate pass (2 misses executed in 1 batched visual call)
    vis.calls = 0
    with install_vit_cache_hook(vis, fe, active_image_hashes=["imgA", "imgB"], populate=True):
        out_pop = vis(hs, grid_thw=thw, return_dict=True)
    assert vis.calls == 1
    assert isinstance(out_pop, BaseModelOutputWithPooling)
    assert tensor_parity(ref_out.last_hidden_state, out_pop.last_hidden_state)["max_abs_diff"] == 0.0
    assert tensor_parity(ref_out.pooler_output, out_pop.pooler_output)["max_abs_diff"] == 0.0
    pop_splits = torch.split(out_pop.pooler_output, split_sizes)
    assert all(tensor_parity(a, b)["max_abs_diff"] == 0.0 for a, b in zip(ref_splits, pop_splits))

    # 2. Partial hit pass (imgA hit, imgB_new miss -> only 1 underlying visual call)
    vis.calls = 0
    with install_vit_cache_hook(vis, fe, active_image_hashes=["imgA", "imgB_new"], populate=False):
        out_partial = vis(hs, grid_thw=thw, return_dict=True)
    assert vis.calls == 1
    assert isinstance(out_partial, BaseModelOutputWithPooling)
    assert tensor_parity(ref_out.pooler_output, out_partial.pooler_output)["max_abs_diff"] == 0.0

    # 3. Full hit pass (both imgA and imgB cached -> 0 visual calls!)
    vis.calls = 0
    with install_vit_cache_hook(vis, fe, active_image_hashes=["imgA", "imgB"], populate=False):
        out_full_hit = vis(hs, grid_thw=thw, return_dict=True)
    assert vis.calls == 0
    assert isinstance(out_full_hit, BaseModelOutputWithPooling)
    assert tensor_parity(ref_out.last_hidden_state, out_full_hit.last_hidden_state)["max_abs_diff"] == 0.0
    assert tensor_parity(ref_out.pooler_output, out_full_hit.pooler_output)["max_abs_diff"] == 0.0

    # 4. Separate variant cache for return_dict=False + output_hidden_states=True tuple output
    ref_tup = vis(hs, grid_thw=thw, return_dict=False, output_hidden_states=True)
    vis.calls = 0
    with install_vit_cache_hook(vis, fe, active_image_hashes=["imgA", "imgB"], populate=True):
        out_tup_pop = vis(hs, grid_thw=thw, return_dict=False, output_hidden_states=True)
    assert vis.calls == 1
    assert isinstance(out_tup_pop, tuple)
    assert tensor_parity(ref_tup[1], out_tup_pop[1])["max_abs_diff"] == 0.0
    assert tensor_parity(ref_tup[2][1], out_tup_pop[2][1])["max_abs_diff"] == 0.0
    vis.calls = 0
    with install_vit_cache_hook(vis, fe, active_image_hashes=["imgA", "imgB"], populate=False):
        out_tup_hit = vis(hs, grid_thw=thw, return_dict=False, output_hidden_states=True)
    assert vis.calls == 0
    assert isinstance(out_tup_hit, tuple)
    assert tensor_parity(ref_tup[1], out_tup_hit[1])["max_abs_diff"] == 0.0


def test_qwen_sca_block_forward_capture_processor_and_cfg_text_len() -> None:
    from diffusers.models.transformers.transformer_qwenimage import QwenDoubleStreamAttnProcessor2_0

    torch.manual_seed(17)
    s_mixed = build_qwen_schedule("MixedFresh-Ref0Cross-Ref1Fresh-Late50", 2)
    assert s_mixed.cross_calls_needed() == tuple(range(30, 56))
    s_add = build_qwen_swap_schedule(3, unchanged_refs=(0, 1), recompute_layers=(), reuse_start=15)
    assert s_add.cross_calls_needed() == tuple(range(30, 56))

    d, h, hd = 32, 2, 16

    class _DummyQwenAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = h
            self.to_q = nn.Linear(d, d, bias=False)
            self.to_k = nn.Linear(d, d, bias=False)
            self.to_v = nn.Linear(d, d, bias=False)
            self.add_q_proj = nn.Linear(d, d, bias=False)
            self.add_k_proj = nn.Linear(d, d, bias=False)
            self.add_v_proj = nn.Linear(d, d, bias=False)
            self.norm_q = nn.LayerNorm(hd)
            self.norm_k = nn.LayerNorm(hd)
            self.norm_added_q = nn.LayerNorm(hd)
            self.norm_added_k = nn.LayerNorm(hd)
            self.to_add_out = nn.Linear(d, d, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(d, d, bias=False), nn.Identity()])
            self.processor = QwenDoubleStreamAttnProcessor2_0()

    class _DummyQwenBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.zero_cond_t = False
            self.attn = _DummyQwenAttn()
            self.img_mod = nn.Linear(d, 6 * d, bias=False)
            self.txt_mod = nn.Linear(d, 6 * d, bias=False)
            self.img_norm1 = nn.LayerNorm(d)
            self.txt_norm1 = nn.LayerNorm(d)
            self.img_norm2 = nn.LayerNorm(d)
            self.txt_norm2 = nn.LayerNorm(d)
            self.img_mlp = nn.Linear(d, d, bias=False)
            self.txt_mlp = nn.Linear(d, d, bias=False)

        def _modulate(self, x: torch.Tensor, mod_params: torch.Tensor, index: torch.Tensor | None = None):
            shift, scale, gate = mod_params.chunk(3, dim=-1)
            return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

    blk = _DummyQwenBlock()
    orig_proc = blk.attn.processor
    sched = build_qwen_schedule("Cross-SameStep-Late50", 2)
    bank = PreRopeQwenKVBank(payload_dtype="bf16", pin_memory=False)
    for call_id in (30, 31):
        bank.entries[(call_id, 0, 0)] = (torch.randn(1, 4, h, hd), torch.randn(1, 4, h, hd))
        bank.entries[(call_id, 0, 1)] = (torch.randn(1, 4, h, hd), torch.randn(1, 4, h, hd))

    # 1. Resident pool path with differing cond (n_text=6) and uncond (n_text=3) lengths + _QwenPreRoPECaptureProcessor
    pool = LastReaderSlotPool((1, 18, h, hd), n_slots=2, dtype=torch.float32, device="cpu")
    ctx_res = _QwenRunCtx(sched, supply_mode="resident", cross_bank=bank, capture_bank=None, capture_calls=frozenset(), resident_gpu_bank=dict(bank.entries), slot_pool=pool, use_triton=False, max_n_text=6)
    ctx_res.group_sizes = [4, 4, 4]
    blk.attn.processor = _QwenPreRoPECaptureProcessor(0, orig_proc, ctx_res)
    assert getattr(blk.attn.processor, "_attention_backend", "missing") is None

    hs = torch.randn(1, 12, d)
    temb = torch.randn(1, d)
    ang_img = torch.linspace(0.0, 1.0, 12).unsqueeze(-1).repeat(1, hd // 2)
    freqs_img = torch.polar(torch.ones_like(ang_img), ang_img)
    for call_id, n_txt in ((30, 6), (31, 3)):
        ctx_res.call = call_id
        enc = torch.randn(1, n_txt, d)
        ang_txt = torch.linspace(0.0, 1.0, n_txt).unsqueeze(-1).repeat(1, hd // 2)
        freqs_txt = torch.polar(torch.ones_like(ang_txt), ang_txt)
        out_enc, out_hs = _per_ref_block_forward_sca(blk, 0, hs, enc, temb, (freqs_img, freqs_txt), ctx_res)
        assert out_enc.shape == (1, n_txt, d) and out_hs.shape == (1, 12, d)
        assert torch.isfinite(out_enc).all() and torch.isfinite(out_hs).all()

    # 2. Sync H2D & Retired-ref fallback path with _QwenPreRoPECaptureProcessor attached
    sched_ret = build_qwen_schedule("Native", 2, retire_steps_by_ref={1: 21})
    ctx_ret = _QwenRunCtx(sched_ret, supply_mode="sync_h2d_bf16", cross_bank=bank, capture_bank=None, capture_calls=frozenset(), use_triton=False)
    ctx_ret.group_sizes = [4, 4, 4]
    ctx_ret.call = 21 * 2
    blk.attn.processor = _QwenPreRoPECaptureProcessor(0, orig_proc, ctx_ret)
    enc4 = torch.randn(1, 4, d)
    ang_txt4 = torch.linspace(0.0, 1.0, 4).unsqueeze(-1).repeat(1, hd // 2)
    freqs_txt4 = torch.polar(torch.ones_like(ang_txt4), ang_txt4)
    out_enc_r, out_hs_r = _per_ref_block_forward_sca(blk, 0, hs, enc4, temb, (freqs_img, freqs_txt4), ctx_ret)
    assert out_enc_r.shape == (1, 4, d) and out_hs_r.shape == (1, 12, d)
    assert torch.isfinite(out_enc_r).all() and torch.isfinite(out_hs_r).all()
