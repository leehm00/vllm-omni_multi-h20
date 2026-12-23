# SPDX-License-Identifier: Apache-2.0
"""Pure within-round (0 B cross-round transfer) noisy-stream FFN skip and late-CFG extrapolation controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch


@dataclass(frozen=True)
class WholeSiteNoisyFFNConfig:
    """Site-level (step, branch, layer_group) noisy-stream FFN skip configuration."""

    enabled: bool = False
    layer_groups: tuple[tuple[int, ...], ...] = ()
    obs_steps: tuple[int, ...] = ()
    skip_sites: frozenset[tuple[int, int, int]] = frozenset()
    alpha: float = 0.0
    mode: Literal["noisy_only", "full_seq"] = "noisy_only"
    start_step: int = 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "layer_groups": [list(int(l) for l in grp) for grp in self.layer_groups],
            "obs_steps": [int(s) for s in self.obs_steps],
            "skip_sites": [list(site) for site in sorted(self.skip_sites)],
            "alpha": float(self.alpha),
            "mode": str(self.mode),
            "start_step": int(self.start_step),
        }


class WholeSiteNoisyFFNController:
    """Within-round noisy-stream FFN anchor/extrapolation controller and Cal12 sensitivity profiler."""

    def __init__(self, cfg: WholeSiteNoisyFFNConfig, *, profiling: bool = False) -> None:
        self.cfg = cfg
        self.profiling = bool(profiling)
        self._layer_group_map: dict[int, int] = {}
        for g_idx, group in enumerate(cfg.layer_groups):
            for layer_idx in group:
                self._layer_group_map[int(layer_idx)] = int(g_idx)
        self._obs_steps_set: frozenset[int] = frozenset(int(s) for s in cfg.obs_steps)
        self._last: dict[tuple[int, int], tuple[torch.Tensor, float]] = {}
        self._old: dict[tuple[int, int], tuple[torch.Tensor, float]] = {}
        self._profile_accum: dict[tuple[int, int, int], list[float | int]] = {}
        self.executed_whole_mlp_skips: int = 0
        self.executed_noisy_slice_skips: int = 0
        self.executed_skip_sites: set[tuple[int, int, int]] = set()
        self.omitted_ffn_rows: int = 0
        self.omitted_ffn_macs: int = 0

    def reset_request(self) -> None:
        """Reset per-request caches and execution audit counters (preserves profiling accumulators)."""
        self.clear()
        self.executed_whole_mlp_skips = 0
        self.executed_noisy_slice_skips = 0
        self.executed_skip_sites.clear()
        self.omitted_ffn_rows = 0
        self.omitted_ffn_macs = 0

    def clear(self) -> None:
        """Release all cached anchor tensors from the current request."""
        self._last.clear()
        self._old.clear()

    def layer_to_group(self, layer_idx: int) -> int | None:
        return self._layer_group_map.get(int(layer_idx))

    def should_observe(self, step_idx: int, branch: int, layer_idx: int) -> bool:
        del branch
        if self.profiling:
            return True
        if not self.cfg.enabled:
            return False
        return int(step_idx) in self._obs_steps_set and self.layer_to_group(layer_idx) is not None

    def should_skip(self, step_idx: int, branch: int, layer_idx: int) -> bool:
        if self.profiling or not self.cfg.enabled:
            return False
        if int(step_idx) < int(self.cfg.start_step):
            return False
        g_idx = self.layer_to_group(layer_idx)
        if g_idx is None:
            return False
        if (int(step_idx), int(branch), int(g_idx)) not in self.cfg.skip_sites:
            return False
        return (int(branch), int(layer_idx)) in self._last

    def record_anchor(self, branch: int, layer_idx: int, sigma: float, ffn_pre_gate: torch.Tensor) -> None:
        key = (int(branch), int(layer_idx))
        if key in self._last:
            self._old[key] = self._last[key]
        self._last[key] = (ffn_pre_gate.detach(), float(sigma))

    def predict(self, branch: int, layer_idx: int, sigma: float) -> torch.Tensor:
        key = (int(branch), int(layer_idx))
        f_last, sigma_last = self._last[key]
        alpha = float(self.cfg.alpha)
        if alpha == 0.0 or key not in self._old:
            return f_last
        f_old, sigma_old = self._old[key]
        denom = float(sigma_last) - float(sigma_old)
        if abs(denom) < 1e-8 or tuple(f_old.shape) != tuple(f_last.shape):
            return f_last
        ratio = max(-2.0, min(2.0, float(float(sigma) - float(sigma_last)) / denom))
        return (f_last + alpha * ratio * (f_last - f_old)).to(dtype=f_last.dtype)

    def reconstruct(
        self,
        branch: int,
        layer_idx: int,
        sigma: float,
        *,
        whole_mlp_bypassed: bool,
        n_rows: int,
        ffn_row_macs: int = 0,
        step_idx: int | None = None,
    ) -> torch.Tensor:
        pred = self.predict(branch, layer_idx, sigma)
        if whole_mlp_bypassed:
            self.executed_whole_mlp_skips += 1
        else:
            self.executed_noisy_slice_skips += 1
        if step_idx is not None:
            g_idx = self.layer_to_group(layer_idx)
            if g_idx is not None:
                self.executed_skip_sites.add((int(step_idx), int(branch), int(g_idx)))
        self.omitted_ffn_rows += int(n_rows)
        self.omitted_ffn_macs += int(n_rows) * int(ffn_row_macs)
        return pred

    def profile_observe(
        self,
        step_idx: int,
        branch: int,
        layer_idx: int,
        sigma: float,
        actual_ffn: torch.Tensor,
    ) -> None:
        g_idx = self.layer_to_group(layer_idx)
        key = (int(branch), int(layer_idx))
        if g_idx is not None and int(step_idx) >= int(self.cfg.start_step) and key in self._last:
            pred = self.predict(branch, layer_idx, sigma)
            if tuple(pred.shape) == tuple(actual_ffn.shape):
                act_f = actual_ffn.detach().float()
                pred_f = pred.detach().float()
                err = float((act_f - pred_f).norm().item() / (act_f.norm().item() + 1e-6))
                skey = (int(step_idx), int(branch), int(g_idx))
                acc = self._profile_accum.get(skey)
                if acc is None:
                    self._profile_accum[skey] = [err, 1]
                else:
                    acc[0] = float(acc[0]) + err
                    acc[1] = int(acc[1]) + 1
        self.record_anchor(branch, layer_idx, sigma, actual_ffn)

    def get_profile_sensitivity(self) -> dict[tuple[int, int, int], float]:
        return {
            skey: float(acc[0]) / float(acc[1])
            for skey, acc in self._profile_accum.items()
            if int(acc[1]) > 0
        }

    def audit_dict(self) -> dict[str, Any]:
        total_skips = int(self.executed_whole_mlp_skips + self.executed_noisy_slice_skips)
        return {
            "enabled": bool(self.cfg.enabled),
            "mode": str(self.cfg.mode),
            "alpha": float(self.cfg.alpha),
            "requested_skip_sites": [list(s) for s in sorted(self.cfg.skip_sites)],
            "executed_whole_mlp_skips": int(self.executed_whole_mlp_skips),
            "executed_noisy_slice_skips": int(self.executed_noisy_slice_skips),
            "executed_total_skips": total_skips,
            "executed_skip_sites": [list(s) for s in sorted(self.executed_skip_sites)],
            "omitted_ffn_rows": int(self.omitted_ffn_rows),
            "omitted_ffn_macs": int(self.omitted_ffn_macs),
        }

    def assert_executed_if_configured(self) -> None:
        total_skips = int(self.executed_whole_mlp_skips + self.executed_noisy_slice_skips)
        if not self.profiling and self.cfg.enabled and len(self.cfg.skip_sites) > 0 and total_skips == 0:
            raise RuntimeError(
                f"WholeSiteNoisyFFNController was enabled with {len(self.cfg.skip_sites)} skip_sites, "
                "but executed_total_skips == 0."
            )


def default_layer_groups(n_layers: int, n_groups: int = 3) -> tuple[tuple[int, ...], ...]:
    """Partition ``range(n_layers)`` into contiguous balanced groups without hardcoding depth order."""
    n_l = int(n_layers)
    n_g = int(n_groups)
    if n_g <= 0:
        raise ValueError(f"n_groups must be >= 1, got {n_groups}")
    if n_l <= 0:
        return ()
    eff_groups = min(n_l, n_g)
    q, r = divmod(n_l, eff_groups)
    groups: list[tuple[int, ...]] = []
    pos = 0
    for idx in range(eff_groups):
        sz = q + (1 if idx < r else 0)
        groups.append(tuple(range(pos, pos + sz)))
        pos += sz
    return tuple(groups)


def build_obs_steps(num_steps: int, *, start_step: int, interval: int) -> tuple[int, ...]:
    """Build observation steps including ``start_step - 1`` (when ``start_step > 0``) and periodic anchors."""
    n_steps = int(num_steps)
    st = max(0, int(start_step))
    iv = max(1, int(interval))
    if n_steps <= 0:
        return ()
    steps: set[int] = set()
    if st > 0:
        steps.add(min(n_steps - 1, st - 1))
    for s in range(st, n_steps, iv):
        steps.add(s)
    return tuple(sorted(steps))


def build_whole_site_skip_plan(
    site_sensitivity: dict[tuple[int, int, int], float],
    *,
    num_steps: int,
    branches: int,
    layer_groups: tuple[tuple[int, ...], ...],
    obs_steps: tuple[int, ...],
    start_step: int,
    skip_fraction: float,
    alpha: float = 0.0,
    mode: Literal["noisy_only", "full_seq"] = "noisy_only",
) -> WholeSiteNoisyFFNConfig:
    """Select lowest-sensitivity non-observation ``(step, branch, group_idx)`` sites up to ``skip_fraction``."""
    n_steps = int(num_steps)
    n_branches = max(1, int(branches))
    n_groups = len(layer_groups)
    st = max(0, int(start_step))
    frac = max(0.0, min(1.0, float(skip_fraction)))
    obs_tuple = tuple(sorted({int(s) for s in obs_steps if 0 <= int(s) < n_steps}))
    obs_set = set(obs_tuple)

    if not obs_set or n_groups <= 0 or n_steps <= st or frac <= 0.0:
        return WholeSiteNoisyFFNConfig(
            enabled=False,
            layer_groups=tuple(tuple(int(x) for x in g) for g in layer_groups),
            obs_steps=obs_tuple,
            skip_sites=frozenset(),
            alpha=float(alpha),
            mode=mode,
            start_step=st,
        )

    min_obs = min(obs_set)
    candidates: list[tuple[int, int, int]] = [
        (s, b, g)
        for s in range(st, n_steps)
        if s not in obs_set and s > min_obs
        for b in range(n_branches)
        for g in range(n_groups)
    ]
    total_sites = len(candidates)
    target_k = min(total_sites, max(0, int(round(total_sites * frac))))
    ranked = sorted(
        candidates,
        key=lambda site: (float(site_sensitivity.get(site, float("inf"))), site[0], site[1], site[2]),
    )
    selected = frozenset(ranked[:target_k])
    return WholeSiteNoisyFFNConfig(
        enabled=bool(selected),
        layer_groups=tuple(tuple(int(x) for x in g) for g in layer_groups),
        obs_steps=obs_tuple,
        skip_sites=selected,
        alpha=float(alpha),
        mode=mode,
        start_step=st,
    )


@dataclass(frozen=True)
class LateCFGExtrapolationConfig:
    """Configuration for late-step CFG negative-branch skipping via velocity-difference hold."""

    enabled: bool = False
    last_k_steps: int = 0
    omnigen2_skip_mode: Literal["img_uncond_only", "both_uncond"] = "img_uncond_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "last_k_steps": int(self.last_k_steps),
            "omnigen2_skip_mode": str(self.omnigen2_skip_mode),
        }


class LateCFGExtrapolationState:
    """Runtime state for late-step CFG negative-branch velocity extrapolation."""

    def __init__(self, cfg: LateCFGExtrapolationConfig) -> None:
        self.cfg = cfg
        self.last_pos_vel: torch.Tensor | None = None
        self.last_neg_vel: torch.Tensor | None = None
        self.last_full_uncond_vel: torch.Tensor | None = None
        self.executed_skipped_steps: list[int] = []
        self.executed_skipped_calls: int = 0
        self.skipped_branch_names: list[str] = []
        self.omitted_macs: int = 0

    def should_skip_step(self, step_idx: int, num_steps: int) -> bool:
        if not self.cfg.enabled or int(self.cfg.last_k_steps) <= 0:
            return False
        start_skip = max(1, int(num_steps) - int(self.cfg.last_k_steps))
        if int(step_idx) < start_skip:
            return False
        return self.last_pos_vel is not None and (
            self.last_neg_vel is not None or self.last_full_uncond_vel is not None
        )

    def record_velocities(
        self,
        pos: torch.Tensor,
        neg: torch.Tensor | None = None,
        full_uncond: torch.Tensor | None = None,
    ) -> None:
        self.last_pos_vel = pos.detach()
        if neg is not None:
            self.last_neg_vel = neg.detach()
        if full_uncond is not None:
            self.last_full_uncond_vel = full_uncond.detach()

    def record_skip(self, step_idx: int, branch_name: str = "neg", omitted_macs: int = 0) -> None:
        if int(step_idx) not in self.executed_skipped_steps:
            self.executed_skipped_steps.append(int(step_idx))
        self.executed_skipped_calls += 1
        if branch_name not in self.skipped_branch_names:
            self.skipped_branch_names.append(str(branch_name))
        self.omitted_macs += int(omitted_macs)

    def extrapolate_neg(
        self,
        pos: torch.Tensor,
        *,
        step_idx: int | None = None,
        branch_name: str = "neg",
        omitted_macs: int = 0,
    ) -> torch.Tensor:
        if self.last_pos_vel is None or self.last_neg_vel is None:
            raise RuntimeError("extrapolate_neg called without prior pos/neg velocities.")
        pred = (pos - (self.last_pos_vel - self.last_neg_vel)).to(dtype=pos.dtype)
        if step_idx is not None:
            self.record_skip(step_idx, branch_name=branch_name, omitted_macs=omitted_macs)
        return pred

    def extrapolate_full_uncond(
        self,
        pos: torch.Tensor,
        *,
        step_idx: int | None = None,
        branch_name: str = "full_uncond",
        omitted_macs: int = 0,
    ) -> torch.Tensor:
        if self.last_pos_vel is None or self.last_full_uncond_vel is None:
            raise RuntimeError("extrapolate_full_uncond called without prior pos/full_uncond velocities.")
        pred = (pos - (self.last_pos_vel - self.last_full_uncond_vel)).to(dtype=pos.dtype)
        if step_idx is not None:
            self.record_skip(step_idx, branch_name=branch_name, omitted_macs=omitted_macs)
        return pred

    def audit_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enabled),
            "last_k_steps": int(self.cfg.last_k_steps),
            "omnigen2_skip_mode": str(self.cfg.omnigen2_skip_mode),
            "executed_skipped_steps": list(self.executed_skipped_steps),
            "executed_skipped_calls": int(self.executed_skipped_calls),
            "skipped_branch_names": list(self.skipped_branch_names),
            "omitted_macs": int(self.omitted_macs),
        }

    def assert_executed_if_configured(self) -> None:
        if self.cfg.enabled and int(self.cfg.last_k_steps) > 0 and self.executed_skipped_calls == 0:
            raise RuntimeError(
                f"LateCFGExtrapolationState was enabled with last_k_steps={self.cfg.last_k_steps}, "
                "but executed_skipped_calls == 0."
            )

    def clear(self) -> None:
        self.last_pos_vel = None
        self.last_neg_vel = None
        self.last_full_uncond_vel = None
