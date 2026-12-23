# SPDX-License-Identifier: Apache-2.0
"""Single-pass GPU-side Per-Ref drift sketch observer, threshold decision logic, and Clean Anchor Pool."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F


def pool_pre_rope_k(k_pre: torch.Tensor, *, pool_stride: int = 4) -> torch.Tensor:
    """Spatially pool [1, S, H, D] Pre-RoPE key on GPU into a compact BF16 sketch [1, S', H, D]."""
    b, s, h, d = int(k_pre.shape[0]), int(k_pre.shape[1]), int(k_pre.shape[2]), int(k_pre.shape[3])
    stride = int(pool_stride)
    if stride <= 1 or s < stride:
        return k_pre.detach().to(dtype=torch.bfloat16).contiguous()
    flat = k_pre.detach().reshape(b, s, h * d).permute(0, 2, 1)
    pooled = F.avg_pool1d(flat, kernel_size=stride, stride=stride)
    sp = int(pooled.shape[-1])
    return pooled.permute(0, 2, 1).reshape(b, sp, h, d).to(dtype=torch.bfloat16).contiguous()


@dataclass
class GpuSketchBank:
    """Compact Pre-RoPE key sketches captured at early warmup ``probe_step`` across ``probe_layers``."""

    probe_step: int
    probe_layers: tuple[int, ...]
    pool_stride: int = 4
    n_refs: int = 0
    entries: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)  # (layer_idx, ref_k) -> [1, S', H, D]
    gpu_cache: dict[str, dict[tuple[int, int], torch.Tensor]] = field(default_factory=dict)
    ref_sha_by_k: dict[int, str] = field(default_factory=dict)
    source_ref_hashes: tuple[str, ...] = ()

    def put_from_device(self, layer_idx: int, ref_k: int, k_pre: torch.Tensor) -> None:
        sk = pool_pre_rope_k(k_pre, pool_stride=self.pool_stride)
        sk_cpu = sk.to(device="cpu", non_blocking=False).contiguous()
        self.entries[(int(layer_idx), int(ref_k))] = sk_cpu
        self.n_refs = max(self.n_refs, int(ref_k) + 1)

    def entries_for_device(self, device: torch.device | str) -> dict[tuple[int, int], torch.Tensor]:
        dev = torch.device(device)
        dkey = str(dev)
        cached = self.gpu_cache.get(dkey)
        if cached is not None and len(cached) == len(self.entries):
            return cached
        moved = {
            k: (v if v.device == dev else v.to(device=dev, non_blocking=False))
            for k, v in self.entries.items()
        }
        self.gpu_cache[dkey] = moved
        return moved

    @property
    def nbytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.entries.values())

    def clear(self) -> None:
        self.entries.clear()
        self.gpu_cache.clear()


@dataclass(frozen=True)
class OnlineSelectorConfig:
    """Frozen threshold & routing configuration calibrated on Cal12."""

    model: Literal["qwen", "flux2", "omnigen2"]
    mode: Literal["cross", "within"] = "cross"
    probe_step: int = 1
    probe_layers: tuple[int, ...] = (0, 4, 10, 17)
    pool_stride: int = 4
    tau_reuse: float = 0.28
    tau_fallback: float = 0.55
    min_reuse_count: int = 1
    always_keep_top1_fresh_if_hetero: float | None = 1.20
    qwen_fallback_mode: Literal["late25", "fresh"] = "late25"
    reuse_start_cross: int = 2
    within_anchor_step: int = 1
    structural_guard_policy: Literal["off", "slot_identity", "slot_and_drop", "strict_set"] = "slot_and_drop"
    anchor_step_stride: int = 1
    handoff_age: int = 0
    refresh_steps: tuple[int, ...] = ()
    handoff_age_by_tier: tuple[int, ...] | None = None
    tiered_start_steps: tuple[int, int] | None = None
    tier_low_ratio: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "mode": self.mode,
            "probe_step": int(self.probe_step),
            "probe_layers": list(self.probe_layers),
            "pool_stride": int(self.pool_stride),
            "tau_reuse": float(self.tau_reuse),
            "tau_fallback": float(self.tau_fallback),
            "min_reuse_count": int(self.min_reuse_count),
            "always_keep_top1_fresh_if_hetero": self.always_keep_top1_fresh_if_hetero,
            "qwen_fallback_mode": self.qwen_fallback_mode,
            "reuse_start_cross": int(self.reuse_start_cross),
            "within_anchor_step": int(self.within_anchor_step),
            "structural_guard_policy": self.structural_guard_policy,
            "anchor_step_stride": int(self.anchor_step_stride),
            "handoff_age": int(self.handoff_age),
            "refresh_steps": [int(x) for x in self.refresh_steps],
            "handoff_age_by_tier": (
                None if self.handoff_age_by_tier is None else [int(x) for x in self.handoff_age_by_tier]
            ),
            "tiered_start_steps": (
                None
                if self.tiered_start_steps is None
                else [int(self.tiered_start_steps[0]), int(self.tiered_start_steps[1])]
            ),
            "tier_low_ratio": float(self.tier_low_ratio),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineSelectorConfig:
        raw_refresh = data.get("refresh_steps")
        refresh_steps = tuple(int(x) for x in raw_refresh) if raw_refresh is not None else ()
        raw_hat = data.get("handoff_age_by_tier")
        handoff_age_by_tier = tuple(int(x) for x in raw_hat) if raw_hat is not None else None
        raw_tss = data.get("tiered_start_steps")
        if raw_tss is not None:
            tss_list = [int(x) for x in raw_tss]
            if len(tss_list) != 2:
                raise ValueError(f"tiered_start_steps must have length 2, got {raw_tss!r}")
            tiered_start_steps: tuple[int, int] | None = (tss_list[0], tss_list[1])
        else:
            tiered_start_steps = None
        raw_tlr = data.get("tier_low_ratio")
        tier_low_ratio = 0.5 if raw_tlr is None else float(raw_tlr)
        return cls(
            model=data["model"],
            mode=data.get("mode", "cross"),
            probe_step=int(data["probe_step"]),
            probe_layers=tuple(int(x) for x in data["probe_layers"]),
            pool_stride=int(data.get("pool_stride", 4)),
            tau_reuse=float(data["tau_reuse"]),
            tau_fallback=float(data["tau_fallback"]),
            min_reuse_count=int(data.get("min_reuse_count", 1)),
            always_keep_top1_fresh_if_hetero=(
                None if data.get("always_keep_top1_fresh_if_hetero") is None else float(data["always_keep_top1_fresh_if_hetero"])
            ),
            qwen_fallback_mode=data.get("qwen_fallback_mode", "late25"),
            reuse_start_cross=int(
                data.get("reuse_start_cross", 2 if data["model"] == "flux2" else (14 if data["model"] == "omnigen2" else 15))
            ),
            within_anchor_step=int(
                data.get("within_anchor_step", 1 if data["model"] == "flux2" else (13 if data["model"] == "omnigen2" else 14))
            ),
            structural_guard_policy=data.get("structural_guard_policy", "slot_and_drop"),
            anchor_step_stride=max(1, int(data.get("anchor_step_stride", 1))),
            handoff_age=max(0, int(data.get("handoff_age", 0) or 0)),
            refresh_steps=refresh_steps,
            handoff_age_by_tier=handoff_age_by_tier,
            tiered_start_steps=tiered_start_steps,
            tier_low_ratio=tier_low_ratio,
        )


@dataclass
class StructuralGuardResult:
    """Deterministic structural identity and lifecycle guard outcome decoupled from drift thresholds."""

    policy: str
    lifecycle_event: Literal["unchanged", "add_ref", "drop_ref", "swap_ref", "unknown"]
    allowed_slots: tuple[int, ...]
    blocked_slots: tuple[int, ...]
    blocked_reasons: dict[int, str]
    removed_source_hashes: tuple[str, ...]
    added_current_hashes: tuple[str, ...]
    force_full_fresh: bool
    force_reason: str
    stale_ref_reads: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "lifecycle_event": self.lifecycle_event,
            "allowed_slots": list(self.allowed_slots),
            "blocked_slots": list(self.blocked_slots),
            "blocked_reasons": {str(k): str(v) for k, v in self.blocked_reasons.items()},
            "removed_source_hashes": list(self.removed_source_hashes),
            "added_current_hashes": list(self.added_current_hashes),
            "force_full_fresh": bool(self.force_full_fresh),
            "force_reason": self.force_reason,
            "stale_ref_reads": int(self.stale_ref_reads),
        }


def compute_bank_version(
    source_ref_hashes: tuple[str, ...] | list[str],
    capture_indices: tuple[int, ...] | list[int],
    payload_dtype: str,
) -> str:
    """Return a deterministic 16-hex version fingerprint for a captured KV bank."""
    payload = f"{tuple(str(h) for h in source_ref_hashes)}|{tuple(sorted(int(x) for x in capture_indices))}|{payload_dtype}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def evaluate_structural_guard(
    *,
    n_refs: int,
    current_hashes: list[str] | tuple[str, ...] | None,
    bank_present_refs: set[int],
    bank_ref_lens: dict[int, int],
    current_ref_tokens: list[int] | tuple[int, ...] | None,
    bank_ref_sha_by_k: dict[int, str] | None,
    bank_source_ref_hashes: tuple[str, ...] | list[str] | None,
    policy: Literal["off", "slot_identity", "slot_and_drop", "strict_set"] = "slot_and_drop",
) -> StructuralGuardResult:
    """Evaluate per-slot identity and source-set lifecycle changes deterministically before drift routing."""
    cur_h = tuple(str(h) for h in current_hashes) if current_hashes else ()
    src_h = tuple(str(h) for h in bank_source_ref_hashes) if bank_source_ref_hashes else ()
    sha_map = {int(k): str(v) for k, v in (bank_ref_sha_by_k or {}).items()}

    allowed: list[int] = []
    blocked: list[int] = []
    blocked_reasons: dict[int, str] = {}

    for k in range(max(0, int(n_refs))):
        if k not in bank_present_refs:
            blocked.append(k)
            blocked_reasons[k] = "missing_in_bank"
            continue
        if current_ref_tokens is not None and k < len(current_ref_tokens) and k in bank_ref_lens:
            if int(bank_ref_lens[k]) != int(current_ref_tokens[k]):
                blocked.append(k)
                blocked_reasons[k] = "token_len_mismatch"
                continue
        if policy != "off" and sha_map and cur_h and k < len(cur_h):
            expected_sha = sha_map.get(k)
            if expected_sha is not None and expected_sha != cur_h[k]:
                blocked.append(k)
                blocked_reasons[k] = "hash_mismatch"
                continue
        allowed.append(k)

    removed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    lifecycle_event: Literal["unchanged", "add_ref", "drop_ref", "swap_ref", "unknown"] = "unknown"
    if src_h and cur_h:
        cur_set = set(cur_h)
        src_set = set(src_h)
        removed = tuple(h for h in src_h if h not in cur_set)
        added = tuple(h for h in cur_h if h not in src_set)
        if not removed and not added:
            lifecycle_event = "unchanged"
        elif added and not removed:
            lifecycle_event = "add_ref"
        elif removed and not added:
            lifecycle_event = "drop_ref"
        else:
            lifecycle_event = "swap_ref"

    force_full_fresh = False
    force_reason = ""
    if not bank_present_refs:
        force_full_fresh = True
        force_reason = "empty_bank"
    elif policy == "slot_and_drop" and lifecycle_event == "drop_ref":
        force_full_fresh = True
        force_reason = "drop_ref_companion_removed"
    elif policy == "strict_set" and removed:
        force_full_fresh = True
        force_reason = "source_ref_set_removed"

    return StructuralGuardResult(
        policy=str(policy),
        lifecycle_event=lifecycle_event,
        allowed_slots=tuple(allowed),
        blocked_slots=tuple(blocked),
        blocked_reasons=blocked_reasons,
        removed_source_hashes=removed,
        added_current_hashes=added,
        force_full_fresh=force_full_fresh,
        force_reason=force_reason,
        stale_ref_reads=0,
    )


def apply_structural_guard_to_decision(
    decision: OnlineDecision,
    guard: StructuralGuardResult,
    mode: str,
) -> OnlineDecision:
    """Enforce deterministic structural guard constraints on a cross-round OnlineDecision."""
    orig_reason = str(getattr(decision, "fallback_reason", "none") or "none")
    if mode != "cross":
        guard_dict = {
            **guard.to_dict(),
            "stale_ref_reads": 0,
            "final_reuse_refs": list(decision.reuse_refs),
            "final_fallback_mode": decision.fallback_mode,
            "final_fallback_reason": orig_reason,
        }
        return OnlineDecision(
            per_ref_scores=dict(decision.per_ref_scores),
            sensitive_ref=decision.sensitive_ref,
            heterogeneity_ratio=decision.heterogeneity_ratio,
            reuse_refs=decision.reuse_refs,
            fresh_refs=decision.fresh_refs,
            fallback_mode=decision.fallback_mode,
            selected_anchor_idx=decision.selected_anchor_idx,
            gpu_sketch_ms=decision.gpu_sketch_ms,
            scalar_sync_ms=decision.scalar_sync_ms,
            plan_update_ms=decision.plan_update_ms,
            total_probe_ms=decision.total_probe_ms,
            structural_guard=guard_dict,
            fallback_reason=orig_reason,
        )

    blocked_set = set(guard.blocked_slots)
    if guard.force_full_fresh:
        new_reuse: tuple[int, ...] = ()
        new_fresh = tuple(sorted(set(decision.fresh_refs) | set(decision.reuse_refs)))
        new_fb: Literal["none", "late25", "full_fresh"] = "full_fresh"
    elif decision.fallback_mode == "full_fresh" or not decision.reuse_refs:
        new_reuse = ()
        new_fresh = tuple(sorted(set(decision.fresh_refs) | set(decision.reuse_refs)))
        new_fb = "full_fresh"
    else:
        kept = [int(k) for k in decision.reuse_refs if int(k) not in blocked_set]
        dropped = [int(k) for k in decision.reuse_refs if int(k) in blocked_set]
        new_reuse = tuple(kept)
        new_fresh = tuple(sorted(set(decision.fresh_refs) | set(dropped)))
        new_fb = "full_fresh" if not kept else decision.fallback_mode

    if new_fb == "full_fresh" and decision.fallback_mode != "full_fresh":
        new_reason = "structural_guard_full_fresh"
    elif new_fb == "late25" and decision.fallback_mode != "late25":
        new_reason = "structural_guard_late25"
    elif new_fb != "none" and orig_reason in ("", "none"):
        new_reason = f"structural_guard_{new_fb}"
    else:
        new_reason = orig_reason

    stale_reads = sum(1 for k in new_reuse if int(k) in blocked_set)
    guard_dict = {
        **guard.to_dict(),
        "stale_ref_reads": int(stale_reads),
        "final_reuse_refs": list(new_reuse),
        "final_fallback_mode": new_fb,
        "final_fallback_reason": new_reason,
    }
    return OnlineDecision(
        per_ref_scores=dict(decision.per_ref_scores),
        sensitive_ref=decision.sensitive_ref,
        heterogeneity_ratio=decision.heterogeneity_ratio,
        reuse_refs=new_reuse,
        fresh_refs=new_fresh,
        fallback_mode=new_fb,
        selected_anchor_idx=decision.selected_anchor_idx,
        gpu_sketch_ms=decision.gpu_sketch_ms,
        scalar_sync_ms=decision.scalar_sync_ms,
        plan_update_ms=decision.plan_update_ms,
        total_probe_ms=decision.total_probe_ms,
        structural_guard=guard_dict,
        fallback_reason=new_reason,
    )


@dataclass
class OnlineDecision:
    per_ref_scores: dict[int, float]
    sensitive_ref: int
    heterogeneity_ratio: float
    reuse_refs: tuple[int, ...]
    fresh_refs: tuple[int, ...]
    fallback_mode: Literal["none", "late25", "full_fresh"]
    selected_anchor_idx: int = 0
    gpu_sketch_ms: float = 0.0
    scalar_sync_ms: float = 0.0
    plan_update_ms: float = 0.0
    total_probe_ms: float = 0.0
    structural_guard: dict[str, Any] | None = None
    fallback_reason: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_ref_scores": {int(k): float(v) for k, v in self.per_ref_scores.items()},
            "sensitive_ref": int(self.sensitive_ref),
            "heterogeneity_ratio": float(self.heterogeneity_ratio),
            "reuse_refs": [int(k) for k in self.reuse_refs],
            "fresh_refs": [int(k) for k in self.fresh_refs],
            "fallback_mode": self.fallback_mode,
            "fallback_reason": str(self.fallback_reason),
            "selected_anchor_idx": int(self.selected_anchor_idx),
            "gpu_sketch_ms": float(self.gpu_sketch_ms),
            "scalar_sync_ms": float(self.scalar_sync_ms),
            "plan_update_ms": float(self.plan_update_ms),
            "total_probe_ms": float(self.total_probe_ms),
            "structural_guard": self.structural_guard,
        }


def decide_per_ref_action(
    scores: dict[int, float],
    cfg: OnlineSelectorConfig,
    *,
    selected_anchor_idx: int = 0,
) -> OnlineDecision:
    """Shared deterministic Per-Ref selection & fallback decision used in both Cal12 calibration and online GPU execution."""
    if not scores:
        return OnlineDecision(
            per_ref_scores={},
            sensitive_ref=0,
            heterogeneity_ratio=1.0,
            reuse_refs=(),
            fresh_refs=(),
            fallback_mode="full_fresh",
            selected_anchor_idx=selected_anchor_idx,
            fallback_reason="missing_bank",
        )

    ordered_keys = sorted(scores)
    reusable_keys = [k for k in ordered_keys if float(scores[k]) < 998.0]
    missing_keys = [k for k in ordered_keys if float(scores[k]) >= 998.0]
    if not reusable_keys:
        return OnlineDecision(
            per_ref_scores=dict(scores),
            sensitive_ref=ordered_keys[0],
            heterogeneity_ratio=1.0,
            reuse_refs=(),
            fresh_refs=tuple(ordered_keys),
            fallback_mode="full_fresh",
            selected_anchor_idx=selected_anchor_idx,
            fallback_reason="no_reusable_refs",
        )

    vals = [float(scores[k]) for k in reusable_keys]
    sens_ref = max(reusable_keys, key=lambda k: scores[k])
    min_val = min(vals)
    max_val = max(vals)
    hetero = float(max_val / max(1e-6, min_val))

    if min_val > cfg.tau_fallback:
        fb: Literal["none", "late25", "full_fresh"] = (
            cfg.qwen_fallback_mode if (cfg.model in ("qwen", "omnigen2") and cfg.qwen_fallback_mode == "late25" and cfg.mode == "cross") else "full_fresh"
        )
        if fb == "late25":
            return OnlineDecision(
                per_ref_scores=dict(scores),
                sensitive_ref=sens_ref,
                heterogeneity_ratio=hetero,
                reuse_refs=tuple(reusable_keys),
                fresh_refs=tuple(missing_keys),
                fallback_mode="late25",
                selected_anchor_idx=selected_anchor_idx,
                fallback_reason="drift_tau_fallback",
            )
        return OnlineDecision(
            per_ref_scores=dict(scores),
            sensitive_ref=sens_ref,
            heterogeneity_ratio=hetero,
            reuse_refs=(),
            fresh_refs=tuple(ordered_keys),
            fallback_mode="full_fresh",
            selected_anchor_idx=selected_anchor_idx,
            fallback_reason="drift_tau_fallback",
        )

    reuse = [k for k in reusable_keys if float(scores[k]) <= cfg.tau_reuse]
    top1_removed = False
    if (
        len(reusable_keys) >= 2
        and cfg.always_keep_top1_fresh_if_hetero is not None
        and hetero >= float(cfg.always_keep_top1_fresh_if_hetero)
        and max_val > 0.65 * float(cfg.tau_reuse)
        and sens_ref in reuse
        and len(reuse) > 1
    ):
        reuse.remove(sens_ref)
        top1_removed = True

    if len(reuse) < int(cfg.min_reuse_count):
        fb_reason = (
            "top1_hetero_guard_min_count"
            if (top1_removed and (len(reuse) + 1) >= int(cfg.min_reuse_count))
            else "tau_reuse_min_count"
        )
        if cfg.model in ("qwen", "omnigen2") and cfg.qwen_fallback_mode == "late25" and cfg.mode == "cross":
            return OnlineDecision(
                per_ref_scores=dict(scores),
                sensitive_ref=sens_ref,
                heterogeneity_ratio=hetero,
                reuse_refs=tuple(reusable_keys),
                fresh_refs=tuple(missing_keys),
                fallback_mode="late25",
                selected_anchor_idx=selected_anchor_idx,
                fallback_reason=fb_reason,
            )
        return OnlineDecision(
            per_ref_scores=dict(scores),
            sensitive_ref=sens_ref,
            heterogeneity_ratio=hetero,
            reuse_refs=(),
            fresh_refs=tuple(ordered_keys),
            fallback_mode="full_fresh",
            selected_anchor_idx=selected_anchor_idx,
            fallback_reason=fb_reason,
        )

    fresh = [k for k in ordered_keys if k not in reuse]
    return OnlineDecision(
        per_ref_scores=dict(scores),
        sensitive_ref=sens_ref,
        heterogeneity_ratio=hetero,
        reuse_refs=tuple(reuse),
        fresh_refs=tuple(fresh),
        fallback_mode="none",
        selected_anchor_idx=selected_anchor_idx,
        fallback_reason="none",
    )


def resolve_per_ref_aging_params(
    decision: OnlineDecision,
    cfg: OnlineSelectorConfig,
    n_refs: int,
) -> tuple[dict[int, int], dict[int, int]]:
    """Resolve per-reference (start_step_by_ref, handoff_age_by_ref) from drift tiers."""
    start_step_by_ref: dict[int, int] = {}
    handoff_age_by_ref: dict[int, int] = {}
    tau = float(cfg.tau_reuse)
    low_ratio = float(cfg.tier_low_ratio)
    tiers = cfg.handoff_age_by_tier
    base_h = max(0, int(getattr(cfg, "handoff_age", 0) or 0))
    scores = decision.per_ref_scores or {}

    for raw_k in decision.reuse_refs:
        k = int(raw_k)
        if not (0 <= k < int(n_refs)):
            continue
        raw_score = scores.get(k, scores.get(str(k)))  # type: ignore[arg-type]
        score_k: float | None = None if raw_score is None else float(raw_score)

        if cfg.mode == "cross" and cfg.tiered_start_steps is not None:
            early_s0, base_s0 = int(cfg.tiered_start_steps[0]), int(cfg.tiered_start_steps[1])
            if score_k is not None and tau > 0.0 and score_k <= low_ratio * tau:
                start_s = early_s0
            else:
                start_s = base_s0
        elif cfg.mode == "cross":
            start_s = int(cfg.reuse_start_cross)
        else:
            start_s = int(cfg.within_anchor_step) + 1

        if tiers:
            if len(tiers) == 1:
                h_k = int(tiers[0])
            elif score_k is None or tau <= 0.0:
                h_k = int(tiers[-1])
            elif len(tiers) == 2:
                h_k = int(tiers[0]) if score_k <= low_ratio * tau else int(tiers[1])
            else:
                if score_k <= 0.4 * tau:
                    h_k = int(tiers[0])
                elif score_k <= 0.75 * tau:
                    h_k = int(tiers[1])
                else:
                    h_k = int(tiers[2])
        else:
            h_k = base_h

        start_step_by_ref[k] = int(start_s)
        handoff_age_by_ref[k] = max(0, int(h_k))

    return start_step_by_ref, handoff_age_by_ref


def diagnose_fallback_reasons_from_rows(
    rows: list[dict[str, Any]],
    cfg: OnlineSelectorConfig,
) -> dict[str, Any]:
    """Attribute fallback_reason across evaluation rows using recorded reasons or score replay."""
    by_reason: dict[str, int] = {}
    source_counts = {"recorded": 0, "replayed": 0, "unknown": 0}
    per_row: list[dict[str, Any]] = []
    fallback_rows = 0

    for idx, row in enumerate(rows):
        dec_dict = row.get("online_decision") if isinstance(row.get("online_decision"), dict) else {}
        rec_reason = row.get("fallback_reason")
        if (rec_reason is None or str(rec_reason).strip() == "") and isinstance(dec_dict, dict):
            rec_reason = dec_dict.get("fallback_reason")

        if rec_reason is not None and str(rec_reason).strip() != "":
            reason = str(rec_reason).strip()
            source = "recorded"
        else:
            raw_scores = row.get("per_ref_scores")
            if not isinstance(raw_scores, dict) and isinstance(dec_dict, dict):
                raw_scores = dec_dict.get("per_ref_scores")
            if isinstance(raw_scores, dict):
                parsed_scores = {int(k): float(v) for k, v in raw_scores.items()}
                dec = decide_per_ref_action(parsed_scores, cfg)
                reason = dec.fallback_reason
                source = "replayed"
            else:
                reason = "unknown"
                source = "unknown"

        source_counts[source] += 1
        by_reason[reason] = by_reason.get(reason, 0) + 1
        fb_mode = row.get("fallback_mode")
        if fb_mode in ("late25", "full_fresh") or reason not in ("none", "unknown"):
            fallback_rows += 1
        per_row.append(
            {
                "index": idx,
                "eval_id": row.get("eval_id"),
                "arm": row.get("arm"),
                "fallback_mode": fb_mode,
                "fallback_reason": reason,
                "source": source,
            }
        )

    return {
        "total_rows": len(rows),
        "fallback_rows": fallback_rows,
        "by_reason": by_reason,
        "source_counts": source_counts,
        "per_row": per_row,
    }


class CleanAnchorEntry:
    def __init__(self, anchor_id: int, round_idx: int, bank: Any, sketch_bank: GpuSketchBank) -> None:
        self.anchor_id = int(anchor_id)
        self.round_idx = int(round_idx)
        self.bank = bank
        self.sketch_bank = sketch_bank
        self.hits = 0
        self.last_used_round = int(round_idx)


class CleanAnchorPool:
    """Pool of verified clean KV banks + early GPU sketches for multi-anchor R=5/R=10 selection."""

    def __init__(self, *, max_anchors: int = 3) -> None:
        self.max_anchors = max(1, int(max_anchors))
        self.entries: list[CleanAnchorEntry] = []
        self._next_id = 0

    def add_clean_anchor(self, bank: Any, sketch_bank: GpuSketchBank, *, round_idx: int) -> int:
        aid = self._next_id
        self._next_id += 1
        ent = CleanAnchorEntry(anchor_id=aid, round_idx=round_idx, bank=bank, sketch_bank=sketch_bank)
        if len(self.entries) >= self.max_anchors and len(self.entries) > 1:
            # Always preserve entries[0] (Round-0 clean anchor); evict LRU among promoted anchors
            victim_idx = min(range(1, len(self.entries)), key=lambda idx: (self.entries[idx].last_used_round, self.entries[idx].hits))
            self.entries[victim_idx].sketch_bank.clear()
            self.entries[victim_idx].bank.clear()
            self.entries.pop(victim_idx)
        self.entries.append(ent)
        return aid

    def mark_hit(self, entry_idx: int, *, round_idx: int) -> None:
        if 0 <= entry_idx < len(self.entries):
            self.entries[entry_idx].hits += 1
            self.entries[entry_idx].last_used_round = int(round_idx)

    def stats(self) -> dict[str, Any]:
        return {
            "num_anchors": len(self.entries),
            "anchors": [
                {"anchor_id": e.anchor_id, "round_idx": e.round_idx, "hits": e.hits, "sketch_kib": round(e.sketch_bank.nbytes / 1024.0, 1)}
                for e in self.entries
            ],
        }

    def clear(self) -> None:
        for e in self.entries:
            e.sketch_bank.clear()
            e.bank.clear()
        self.entries.clear()


class GpuOnlineDriftObserver:
    """Zero-D2H-tensor-copy GPU accumulator evaluated at ``probe_step``; syncs only ``n_refs`` scalars."""

    def __init__(
        self,
        cfg: OnlineSelectorConfig,
        n_refs: int,
        sketch_banks: list[GpuSketchBank],
        *,
        device: torch.device | str,
    ) -> None:
        self.cfg = cfg
        self.n_refs = int(n_refs)
        self.probe_step = int(cfg.probe_step)
        self.probe_layers = frozenset(int(l) for l in cfg.probe_layers)
        self.sketch_banks = list(sketch_banks)
        self.device = torch.device(device)
        self.num_anchors = max(1, len(self.sketch_banks))

        self._anchor_dev_entries: list[dict[tuple[int, int], torch.Tensor]] = [{} for _ in self.sketch_banks]
        self._num_sq = torch.zeros((self.num_anchors, self.n_refs), dtype=torch.float32, device=self.device)
        self._den_sq = torch.zeros((self.num_anchors, self.n_refs), dtype=torch.float32, device=self.device)
        self._incompatible: set[tuple[int, int]] = set()
        self._observed_any = False
        self.gpu_sketch_s = 0.0
        self.scalar_sync_s = 0.0
        self.plan_update_s = 0.0
        self.decision: OnlineDecision | None = None

    def observe_layer(self, layer_idx: int, ref_k: int, k_pre_gpu: torch.Tensor) -> None:
        if int(layer_idx) not in self.probe_layers or int(ref_k) >= self.n_refs:
            return
        t0 = time.perf_counter()
        sk_cur = pool_pre_rope_k(k_pre_gpu, pool_stride=self.cfg.pool_stride).float()
        rk = int(ref_k)
        li = int(layer_idx)
        for a_idx, sb in enumerate(self.sketch_banks):
            entries = self._anchor_dev_entries[a_idx]
            if not entries and sb.entries:
                entries = sb.entries_for_device(self.device)
                self._anchor_dev_entries[a_idx] = entries
            sk_ref = entries.get((li, rk))
            if sk_ref is None:
                continue
            ref_f = sk_ref.float()
            # Reject sequence-length mismatches (e.g., swapped reference with different spatial tokens)
            if int(sk_cur.shape[1]) != int(ref_f.shape[1]):
                self._incompatible.add((a_idx, rk))
                continue
            diff = sk_cur - ref_f
            self._num_sq[a_idx, rk] += (diff * diff).sum()
            self._den_sq[a_idx, rk] += (ref_f * ref_f).sum()
            self._observed_any = True
        self.gpu_sketch_s += time.perf_counter() - t0

    def finalize_and_decide(self) -> OnlineDecision:
        if self.decision is not None:
            return self.decision
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_sync0 = time.perf_counter()
        rel_mat = torch.sqrt(self._num_sq / self._den_sq.clamp_min(1e-8))
        # Single tiny host sync: only num_anchors x n_refs floats
        host_mat = rel_mat.detach().cpu().tolist()
        den_mat = self._den_sq.detach().cpu().tolist()
        self.scalar_sync_s = time.perf_counter() - t_sync0

        t_plan0 = time.perf_counter()
        eff_mat: list[list[float]] = [
            [
                999.0
                if ((a_idx, k) in self._incompatible or float(den_mat[a_idx][k]) <= 0.0)
                else float(host_mat[a_idx][k])
                for k in range(self.n_refs)
            ]
            for a_idx in range(self.num_anchors)
        ]
        best_anchor = 0
        if self._observed_any and self.num_anchors > 1:
            # Prefer anchor with lowest worst-case (and mean) per-ref drift
            best_anchor = min(
                range(self.num_anchors),
                key=lambda a: (max(eff_mat[a]), sum(eff_mat[a]) / max(1, len(eff_mat[a]))),
            )
        scores: dict[int, float] = {k: eff_mat[best_anchor][k] for k in range(self.n_refs)}
        dec = decide_per_ref_action(scores, self.cfg, selected_anchor_idx=best_anchor)
        self.plan_update_s = time.perf_counter() - t_plan0

        dec.gpu_sketch_ms = 1000.0 * self.gpu_sketch_s
        dec.scalar_sync_ms = 1000.0 * self.scalar_sync_s
        dec.plan_update_ms = 1000.0 * self.plan_update_s
        dec.total_probe_ms = dec.gpu_sketch_ms + dec.scalar_sync_ms + dec.plan_update_ms
        self.decision = dec
        return dec
