# vllm-omni_multi-h20

Standalone H20 (`96 GiB`) benchmark & evaluation suite for **Multi-Reference Multi-Round Image Editing** (`Qwen-Image-Edit-2509` zero-offload + `FLUX.2-klein-4B`).

## Shards Overview (`S0`–`S7`)

- **`S0`** (`h20_suite/s0_kernels_pcie.py`): H20 PCIe H2D/D2H bandwidth sweep (`64/256/512 MiB`, Paged vs Pinned, BF16 vs INT8), FP32 RoPE parity, Triton fused INT8 dequant+RoPE+scatter microbenchmark, and `LastReaderSlotPool (n_slots=2)` VRAM verification.
- **`S1`** (`h20_suite/s1_qwen_waterfall.py`): Zero-offload `Qwen-Image-Edit-2509` waterfall (`512²` & `1024²` × `K=1..4`), ABBA zero-drift `C1(VAE)+C2-ViT` parity (`max_diff == 0`) & speedups, and `swap2/swap3` head vs tail per-image hits.
- **`S2`** (`h20_suite/s2_qwen_cross_ladder.py`): Qwen `multiref_dev6` `Late50` mechanism controls (`Native`, `Within-Late50`, `Cross-SameStep-Late50`, `Cross-SameStep-Late25`, `Cross-StaticStep8-Late50`, `MixedFresh`) + 4-tier system supply ladder (`Resident`, `Sync-BF16`, `Async-BF16`, `Async-INT8-Fused` + `C1+C2-ViT`).
- **`S3`** (`h20_suite/s3_qwen_r5_session.py`): Qwen `R=5` multi-round session amortization (`512²` & `1024²`), single-pass selective capture (`steps 15..27`), break-even round, and Probe F (`Fixed Round-0 Clean Anchor` vs `Mid-Session Refresh`).
- **`S4`** (`h20_suite/s4_flux2_p1_r5.py`): `FLUX.2-klein-4B` selective `(2,3)` INT8 capture (`~0.78 GB` vs `2.95 GB` BF16), 7-arm ladder, `R=5` session amortization + `dev_sco1` drift gating fallback, and off-lock 2-session PCIe contention (`512²` & `1024²`).
- **`S5`** (`h20_suite/s5_probes_swap_retire.py`): Probe C single-ref swap coupling sweep (`0% / 15% / 30% / 100%` recompute layers + Old-Asset Ghosting `CLIP` audit) and Probe E late-step `Noisy -> Ref_k` attention decay & final-25% retirement on both Qwen-2509 and FLUX.2-klein-4B.
- **`S6`** (`h20_suite/s6_holdout12_eval.py`): Strictly-disjoint 12-case `assets/multiref_holdout12` evaluation on both Qwen-2509 and FLUX.2-klein-4B, with category breakdowns and early-step drift gating ROC/threshold sweep.
- **`S7`** (`h20_suite/s7_longterm_roadmap.py`): Long-term research roadmap closure — Scenario `S4` Add/Drop Pre-RoPE position remapping, Probe E2 attention-guided `block_align=16` spatial token pruning, Probe B per-ref selective `SCA` vs whole-bundle & strong within-round baseline, Probe F `R=10` chain stability, and H20-calibrated multi-tenant discrete-event simulator.

## One-Command H20 Run

```bash
git clone https://github.com/leehm00/vllm-omni_multi-h20.git
cd vllm-omni_multi-h20

# 1. CPU preflight check (verifies all 3 frozen asset SHA-256 bundles + model paths + GPUs)
bash scripts/run_h20.sh --dry-run --check-inputs

# 2. Fast GPU smoke (~10-15 min across all idle H20 cards)
bash scripts/run_h20.sh --mode smoke

# 3. Full formal H20 suite (auto-schedules all 8 shards S0..S7 across all idle H20 cards; --resume continues interrupted runs)
bash scripts/run_h20.sh
```

After completion, print and copy back `<run_dir>/h20_summary.md` (default under `/data7/homie/data/vllm-omni-multi-h20/...`).
