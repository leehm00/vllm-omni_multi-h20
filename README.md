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

## Phase-2 Publication Suite (`H0`–`H3`, `v2`)

The `v2` suite adds a two-stage publication-grade evaluation across 5 strictly-disjoint asset bundles (`188` SHA-verified files across `multiref_dev6`, `waterfall_k1_4`, `multiref_cal12`, `multiref_holdout12` (`Val12`), and `multiref_final36` (`Final36`)):

- **Stage 1** (`H0`, `H1F_cal`, `H1Q_cal`):
  - **`H0`**: Fair uninstrumented timing audit (`Native-Uninstrumented` vs GPU probe vs old CPU probe + `Resident-BF16` preload accounting), packed single-DMA INT8 vs unpacked pinned/paged transfer breakdown, and single-pass live vs static schedule parity.
  - **`H1F_cal` / `H1Q_cal`**: Threshold calibration on `assets/multiref_cal12` (`Cal12`) producing frozen `frozen_calibration_{flux2,qwen}.json` (`Online-PerRef`, `Strong-Within-PerRef`, `TeaCache-Safe`, `TeaCache-Fast`). Zero peeking into `Val12` or `Final36`.
- **Stage 2** (`H1F`, `H1Q`, `H2F`, `H2Q`, `H3S`, `H3FF`, `H3FQ_a`, `H3FQ_b`):
  - **`H1F` / `H1Q`**: 10-arm `Val12` comparison (`Native`, `Strong-Within-PerRef`, `TeaCache-Safe/Fast`, `Cross-WholeBundle`, `Cross-Fixed-Safe`, `Fixed-Ref0`, `Random-PerRef`, single-pass `Online-PerRef`, `Oracle-PerRef`) with `PSNR/SSIM/LPIPS/CLIP-T/Per-Ref CLIP-I` and paired 95% bootstrap CIs.
  - **`H2F` / `H2Q`**: `R=5` matched-seed sessions (`512²` & `1024²`), `S3` head/tail swap, `S4` dynamic `Add-Ref`/`Drop-Ref` Pre-RoPE remapping, and `R=10` `CleanAnchorPool` ablation.
  - **`H3S`**: Real host-RAM constrained `LRU vs ValueDensity` eviction, tight-RAM calibrated simulator, packed single-DMA vs unpacked INT8 2-session PCIe contention, and orthogonal composition (`Online-PerRef + Probe E + AttnPrune-75%`).
  - **`H3FF` / `H3FQ_a` / `H3FQ_b`**: Strictly frozen `Final36` (`108` eval points/model across all 6 OmniContext categories; optionally pass `--enable-vlm-judge` when offline `Qwen2.5-VL` weights exist).

```bash
# 1. Preflight verify all 5 asset bundles + calibration setup
bash scripts/run_h20_v2.sh --dry-run --check-inputs

# 2. Fast GPU smoke (~10-15 min across idle GPUs)
bash scripts/run_h20_v2.sh --mode smoke

# 3. Full formal Phase-2 H20 suite (auto-resumable via --resume <run_dir>)
bash scripts/run_h20_v2.sh
```

After completion, inspect `<run_dir>/h20_v2_summary.md`.

## Phase-2.1 Incremental Baselines & Public Datasets (`H4B` + `H4D`, `v2.1`)

Adds strictly **naive pure-PyTorch** external baselines (`Cache-DiT` DBCache without TaylorSeer/SCM, `ToCa` with unified `all_image` scope, and multi-ref `RegionE` without Triton kernels), explicitly separating `Online-PerRef-AlgoOnly` (BF16 resident, no C1+C2) vs `Online-PerRef-FullSystem` (Async Packed INT8 + C1+C2), plus optional `MagicBrush` / `ImgEdit-Bench` multi-turn sessions (`H4D`, skipped gracefully if absent):

```bash
# 1. CPU preflight check
bash scripts/run_h20_v2_1.sh --dry-run --check-inputs

# 2. Run H4B + H4D incrementally, reusing Cal12 Online-PerRef/TeaCache thresholds from an existing v2 run
bash scripts/run_h20_v2_1.sh --v2-run-dir /data7/homie/data/vllm-omni-multi-h20/<v2_run_dir>

# 3. Or run standalone and point explicitly to offline MagicBrush / ImgEdit-Bench directories
bash scripts/run_h20_v2_1.sh \
  --magicbrush-dir /data7/homie/datasets/MagicBrush \
  --imgedit-dir /data7/homie/datasets/ImgEdit
```

## Plan A Incremental Closure (`P1 + P2 -> P3`, zero Final36 leakage)

- **`scripts/run_h20_planA.sh`**:
  - `--phase p1_p2` *(default)*: closes core method attribution (`H1Q_cal`, `H1F_cal` with automatic calibration reuse from `frozen_calibration_h4b_*.json`, `H0`, `H1Q`, `H1F`, `H4DQ`) + P2 mechanism probes (`H5Q_probe`: 4-arm `Online-PerRef + CacheDiT` discriminator & `TeaCache-Conservative`; `H5Q_scale` / `H5F_scale`: `K=1..4 × 512²/1024²` scaling).
  - `--phase all`: adds P3 (`H2Q`, `H2F`, `H3S`, `H3FF`, `H3FQ_a`, `H3FQ_b`).
  - Run `python scripts/summarize_h20_v2.py <existing_run_dir>` to retroactively render clean `MSE-PSNR / Fin-PSNR / Exact%` and `case_id`-clustered 95% CIs on already-finished `v2.1` directories.

## P0 Diagnostic & Gate Suite (`H8O_p0_*` / `H8Q_p0_*`)

Verifies the three P0 fixes and mechanism gates strictly on `Cal12` / `Val12` (zero `Final36` leakage): deterministic reference-hash/version guard (`stale_ref_reads == 0`), OmniGen2 `tail_safe` `Cal12` selector calibration, `C2-ViT` batch-exact cache parity (eliminating Qwen2.5-VL BF16 batch-size non-associativity drift), 3-source (`cross` / `within` / `fresh`) oracle headroom on OmniGen2 & Qwen, and Qwen temporal `anchor_step_stride=2` bank storage compression.

```bash
# 1. CPU preflight check
bash scripts/run_h20_p0_gates.sh --dry-run --check-inputs

# 2. Fast GPU smoke (~10-20 min)
bash scripts/run_h20_p0_gates.sh --mode smoke

# 3. Formal P0 gates (writes <run_dir>/P0_GATE_REPORT.md)
bash scripts/run_h20_p0_gates.sh --mode formal
```

## Qwen-Image-Edit-2509-Lightning-8Step Full Matrix (`H9QL_*`)

Evaluates the same 20B `Qwen-Image-Edit-2509` backbone under 8-step distilled inference (`cfg=1.0`, `branches=1`) using the LightX2V exponential-shift `FlowMatchEulerDiscreteScheduler` (`base_shift=max_shift=log(3)`) and pure-PyTorch zero-`peft` in-place LoRA fusion. Auto-discovers `/data7/homie/models/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors` (or override via `QWEN_LIGHTNING_LORA`). Runs all 7 shards (`H9QL_cal`, `H9QL_val`, `H9QL_f36_a`, `H9QL_f36_b`, `H9QL_pub`, `H9QL_scale`, `H9QL_mech_oracle`), also integrated into `scripts/run_h20_matrix_closure.sh` and `MAIN_TABLE_MATRIX.md`.

```bash
# 1. CPU preflight check (verifies Qwen base weights + Lightning 8-step LoRA)
bash scripts/run_h20_qwen_lightning8.sh --dry-run --check-inputs

# 2. Fast GPU smoke
bash scripts/run_h20_qwen_lightning8.sh --mode smoke

# 3. Full formal H9QL matrix
bash scripts/run_h20_qwen_lightning8.sh --mode formal
```

## H12 External Multi-Ref Baselines & Native-Resolution Suite (`RefAdapt-DiT`, `ToPi`, `CacheEdit`, `Qwen-Image-2.1`)

Evaluates modern multi-reference external baselines at untouched **native resolution** (`--resolution-mode native`, hydrating from `assets/multiref_*_native` or `MULTIH20_OMNICONTEXT_DIR` without downscaling to `512^2`):
- **RefAdapt-DiT** (`RefAdapt-Within` & `RefAdapt-Within+Cross`) on `Qwen-Image-Edit-2509` and `Qwen-Image-Edit-2509-Lightning-8Step`.
- **ToPi** (`ToPi` vs matched-budget `Uniform-Downsample`) on `FLUX.2-klein-4B`, `Qwen-Image-Edit-2509`, and `Qwen-Image-Edit-2509-Lightning-8Step`.
- **CacheEdit** (`R1 -> R2` single-ref sanity + multi-ref local/scene-change) on `Qwen-Image-Edit-2509`.
- **Qwen-Image-2.1 Native KV** (`Qwen21-NoKV`, `Qwen21-NativeKV`, `Qwen21-CrossRoundPrefixKV`, and head vs tail swap-prefix probe) with graceful skip if weights or `diffusers.QwenImage21Pipeline` are unavailable.

```bash
# 0. Optional: materialize native-resolution asset bundles from OmniContext Arrow shards
python scripts/build_native_assets.py --splits cal12,holdout12,final36

# 1. CPU preflight check (verifies frozen/native assets, OmniContext, Qwen-2.1 availability, and idle GPUs)
bash scripts/run_h20_h12_baselines.sh --dry-run --check-inputs

# 2. Fast 1-case native-resolution GPU smoke
bash scripts/run_h20_h12_baselines.sh --mode smoke

# 3. Full formal H12 suite (20 shards: H12_smoke -> Stage 1 Cal12 including H12QL_topi_cal -> Stage 2 Val12 / Final36 / Qwen21; auto-resumable via --resume <run_dir>)
bash scripts/run_h20_h12_baselines.sh --mode all

# 4. Run Qwen-Image-2.1 Native KV shard using a separate diffusers environment
bash scripts/run_h20_h12_baselines.sh --mode qwen21 --qwen21-python /path/to/qwen21-env/bin/python
```

After completion, inspect `<run_dir>/H12_BASELINES_SUMMARY.md` and `<run_dir>/H12_BASELINES_SUMMARY.json`.

