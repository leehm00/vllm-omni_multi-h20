# SPDX-License-Identifier: Apache-2.0
"""Unified SCA scheduling & runtime metadata contract shared across Qwen and FLUX.2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch

SCAState = Literal["stable", "sensitive", "coupled", "redundant"]
VALID_SCA_STATES: tuple[SCAState, ...] = ("stable", "sensitive", "coupled", "redundant")


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_sorted_unique_int_list(name: str, values: list[int]) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list[int], got {type(values).__name__}")
    for item in values:
        if not _is_nonneg_int(item):
            raise ValueError(f"{name} elements must be non-negative int, got {item!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates: {values}")
    if values != sorted(values):
        raise ValueError(f"{name} must be sorted ascending: {values}")


@dataclass
class SCARefPlan:
    """Unified per-reference SCA contract (policy fields + runtime metadata)."""

    ref_id: str = ""
    ref_idx: int = 0
    state: SCAState = "stable"
    reuse_steps: list[int] = field(default_factory=list)
    within_reuse_steps: list[int] = field(default_factory=list)
    recompute_layers: list[int] = field(default_factory=list)
    retire_step: int | None = None
    token_mask: torch.Tensor | None = None
    sync_refresh_group: int | None = None
    # Runtime metadata fields (Track B / §5.3.1 / §5.4 alignment)
    ref_sha256: str = ""
    anchor_step: int | None = None
    source_round: int | None = None
    role: str = "S2_private"
    expected_remaining_uses: int = 1
    quality_risk_score: float = 0.0
    validity: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not _is_nonneg_int(self.ref_idx):
            raise ValueError(f"ref_idx must be non-negative int, got {self.ref_idx!r}")
        if not self.ref_id:
            self.ref_id = f"ref_{self.ref_idx}"
        if not isinstance(self.ref_id, str):
            raise ValueError(f"ref_id must be a str, got {self.ref_id!r}")
        if self.state not in VALID_SCA_STATES:
            raise ValueError(f"Invalid SCA state {self.state!r}; expected one of {VALID_SCA_STATES}")
        if isinstance(self.reuse_steps, tuple):
            self.reuse_steps = list(self.reuse_steps)
        if isinstance(self.within_reuse_steps, tuple):
            self.within_reuse_steps = list(self.within_reuse_steps)
        if isinstance(self.recompute_layers, tuple):
            self.recompute_layers = list(self.recompute_layers)
        self.reuse_steps = sorted(set(int(s) for s in self.reuse_steps))
        self.within_reuse_steps = sorted(set(int(s) for s in self.within_reuse_steps))
        self.recompute_layers = sorted(set(int(l) for l in self.recompute_layers))
        _validate_sorted_unique_int_list("reuse_steps", self.reuse_steps)
        _validate_sorted_unique_int_list("within_reuse_steps", self.within_reuse_steps)
        _validate_sorted_unique_int_list("recompute_layers", self.recompute_layers)

        if self.retire_step is not None:
            if not _is_nonneg_int(self.retire_step):
                raise ValueError(f"retire_step must be None or non-negative int, got {self.retire_step!r}")
            for step in self.reuse_steps:
                if step >= self.retire_step:
                    raise ValueError(
                        f"reuse_steps contains step {step} >= retire_step {self.retire_step} for ref_id={self.ref_id!r}"
                    )
        if self.token_mask is not None:
            if not isinstance(self.token_mask, torch.Tensor):
                self.token_mask = torch.tensor(self.token_mask, dtype=torch.bool)
            if self.token_mask.ndim != 1 or self.token_mask.dtype != torch.bool:
                raise ValueError(
                    f"token_mask must be 1D torch.bool tensor, got shape={tuple(self.token_mask.shape)} dtype={self.token_mask.dtype}"
                )
        if self.sync_refresh_group is not None and not _is_nonneg_int(self.sync_refresh_group):
            raise ValueError(
                f"sync_refresh_group must be None or non-negative int, got {self.sync_refresh_group!r}"
            )
        if self.anchor_step is not None and not _is_nonneg_int(self.anchor_step):
            raise ValueError(f"anchor_step must be None or non-negative int, got {self.anchor_step!r}")
        if self.source_round is not None and not _is_nonneg_int(self.source_round):
            raise ValueError(f"source_round must be None or non-negative int, got {self.source_round!r}")

    @classmethod
    def from_obj(cls, obj: SCARefPlan | dict[str, Any], ref_idx: int = 0) -> SCARefPlan:
        if isinstance(obj, cls):
            return obj
        idx = int(obj.get("ref_idx", ref_idx))
        ref_id = str(obj.get("ref_id") or f"ref_{idx}")
        retire = obj.get("retire_step")
        mask = obj.get("token_mask")
        if mask is not None and not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool)
        return cls(
            ref_id=ref_id,
            ref_idx=idx,
            state=obj.get("state", "stable"),
            reuse_steps=list(obj.get("reuse_steps", [])),
            within_reuse_steps=list(obj.get("within_reuse_steps", [])),
            recompute_layers=list(obj.get("recompute_layers", [])),
            retire_step=None if retire is None else int(retire),
            token_mask=mask,
            sync_refresh_group=obj.get("sync_refresh_group"),
            ref_sha256=str(obj.get("ref_sha256", "")),
            anchor_step=obj.get("anchor_step"),
            source_round=obj.get("source_round"),
            role=str(obj.get("role", "S2_private")),
            expected_remaining_uses=int(obj.get("expected_remaining_uses", 1)),
            quality_risk_score=float(obj.get("quality_risk_score", 0.0)),
            validity=dict(obj["validity"]) if obj.get("validity") is not None else None,
        )

    def is_active_at_step(self, step: int) -> bool:
        if not _is_nonneg_int(step):
            raise ValueError(f"step must be non-negative int, got {step!r}")
        return self.retire_step is None or step < self.retire_step

    def should_reuse(self, step_idx: int, layer_idx: int) -> bool:
        if not self.is_active_at_step(step_idx):
            return False
        if step_idx not in self.reuse_steps:
            return False
        if layer_idx in self.recompute_layers:
            return False
        return True

    def as_policy_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("token_mask", None)
        d["token_mask_active"] = int(self.token_mask.sum().item()) if self.token_mask is not None else None
        d["token_mask_len"] = int(self.token_mask.numel()) if self.token_mask is not None else None
        return d


@dataclass
class SessionPlan:
    """Session-level collection of per-reference SCA plans."""

    session_id: str
    ref_plans: list[SCARefPlan]
    retire_block_align: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id:
            raise ValueError(f"session_id must be a non-empty str, got {self.session_id!r}")
        if not isinstance(self.retire_block_align, int) or isinstance(self.retire_block_align, bool) or self.retire_block_align < 1:
            raise ValueError(f"retire_block_align must be int >= 1, got {self.retire_block_align!r}")
        if not isinstance(self.ref_plans, list) or not self.ref_plans:
            raise ValueError("ref_plans must be a non-empty list[SCARefPlan]")
        seen_ids: set[str] = set()
        for plan in self.ref_plans:
            if not isinstance(plan, SCARefPlan):
                raise ValueError(f"ref_plans elements must be SCARefPlan, got {type(plan).__name__}")
            if plan.ref_id in seen_ids:
                raise ValueError(f"Duplicate ref_id in SessionPlan: {plan.ref_id!r}")
            seen_ids.add(plan.ref_id)

    def get_plan(self, ref_id: str) -> SCARefPlan:
        for plan in self.ref_plans:
            if plan.ref_id == ref_id:
                return plan
        raise KeyError(f"Unknown ref_id={ref_id!r} in session {self.session_id!r}")

    def active_plans_at_step(self, step: int) -> list[SCARefPlan]:
        return [plan for plan in self.ref_plans if plan.is_active_at_step(step)]

    def compact_indices_for(self, ref_id: str) -> torch.Tensor | None:
        plan = self.get_plan(ref_id)
        if plan.token_mask is None:
            return None
        return compact_active_indices(plan.token_mask, block_align=self.retire_block_align)


def compact_active_indices(mask: torch.Tensor, block_align: int = 16) -> torch.Tensor:
    """Extract sorted int32 active token indices, padded up to ``block_align`` if needed."""
    if not isinstance(mask, torch.Tensor) or mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError(
            f"mask must be a 1D torch.bool tensor, got {type(mask).__name__} "
            f"ndim={getattr(mask, 'ndim', None)} dtype={getattr(mask, 'dtype', None)}"
        )
    if not isinstance(block_align, int) or isinstance(block_align, bool) or block_align < 1:
        raise ValueError(f"block_align must be int >= 1, got {block_align!r}")

    active = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
    n_active = int(active.numel())
    if n_active == 0 or block_align == 1 or (n_active % block_align == 0):
        return active

    seq_len = int(mask.numel())
    target_m = min(seq_len, ((n_active + block_align - 1) // block_align) * block_align)
    extra_needed = target_m - n_active
    if extra_needed <= 0:
        return active
    inactive = torch.nonzero(~mask, as_tuple=False).squeeze(-1).to(torch.int32)[:extra_needed]
    combined = torch.cat([active, inactive], dim=0)
    return torch.sort(combined).values


def make_static_plan(
    ref_id: str,
    total_steps: int,
    *,
    ref_idx: int = 0,
    reuse_steps: list[int] | None = None,
    recompute_layers: list[int] | None = None,
    state: SCAState = "stable",
    sync_refresh_group: int | None = None,
    ref_sha256: str = "",
) -> SCARefPlan:
    if not _is_nonneg_int(total_steps) or total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
    steps = list(range(1, total_steps)) if reuse_steps is None else list(reuse_steps)
    return SCARefPlan(
        ref_id=ref_id,
        ref_idx=ref_idx,
        state=state,
        reuse_steps=steps,
        recompute_layers=list(recompute_layers or []),
        sync_refresh_group=sync_refresh_group,
        ref_sha256=ref_sha256,
    )


def make_masked_retention_plan(
    ref_id: str,
    total_steps: int,
    seq_len: int,
    retention_ratio: float,
    *,
    ref_idx: int = 0,
    block_align: int = 16,
    reuse_steps: list[int] | None = None,
    state: SCAState = "sensitive",
    seed: int = 0,
    sync_refresh_group: int | None = None,
) -> SCARefPlan:
    if not _is_nonneg_int(total_steps) or total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
    if not _is_nonneg_int(seq_len) or seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len!r}")
    if not (0.0 <= float(retention_ratio) <= 1.0):
        raise ValueError(f"retention_ratio must be in [0, 1], got {retention_ratio!r}")
    if not isinstance(block_align, int) or isinstance(block_align, bool) or block_align < 1:
        raise ValueError(f"block_align must be >= 1, got {block_align!r}")

    mask = torch.zeros(seq_len, dtype=torch.bool)
    if float(retention_ratio) >= 1.0:
        mask.fill_(True)
    elif float(retention_ratio) > 0.0:
        raw_keep = int(round(seq_len * float(retention_ratio)))
        if block_align > 1 and seq_len >= block_align:
            aligned_keep = ((max(1, raw_keep) + block_align - 1) // block_align) * block_align
            aligned_keep = min(seq_len - (seq_len % block_align), aligned_keep)
            if aligned_keep == 0:
                aligned_keep = min(seq_len, block_align)
        else:
            aligned_keep = max(1, min(seq_len, raw_keep))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        perm = torch.randperm(seq_len, generator=gen)
        mask[perm[:aligned_keep]] = True

    steps = list(range(1, total_steps)) if reuse_steps is None else list(reuse_steps)
    return SCARefPlan(
        ref_id=ref_id,
        ref_idx=ref_idx,
        state=state,
        reuse_steps=steps,
        recompute_layers=[],
        token_mask=mask,
        sync_refresh_group=sync_refresh_group,
    )
