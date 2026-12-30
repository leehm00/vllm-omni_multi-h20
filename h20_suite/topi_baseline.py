# SPDX-License-Identifier: Apache-2.0
"""Faithful ToPi (arXiv:2602.01609) training-free token pruning and Uniform-Downsample control.

Supports:
- Stage 1 (offline calibration on Cal12): layer-sensitivity scoring ``S^(l)`` to select anchor layers.
- Stage 2 (online scoring + physical slicing): chunked ``Q x K`` softmax attention-mass x V-norm scoring
  ``I_j`` on anchor layers, followed by physical sequence slicing for real FLOP & latency reduction.
- Matched-budget ``Uniform-Downsample`` 2D spatial stride control arm returning the exact same ``n_kept``.
"""

from __future__ import annotations

import contextlib
import gc
import math
import time
import types
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch
from PIL import Image

from .flux2_runtime import estimate_flux2_macs
from .metrics import rgb_sha256
from .native_resolution import align_native_wh, resolve_case_images_for_mode, resolve_native_canvas
from .qwen_runtime import TOTAL_STEPS, _calculate_dimensions, per_ref_qwen_call_macs


@dataclass
class ToPiConfig:
    """Configuration for ToPi training-free token pruning and Uniform-Downsample control."""

    keep_ratio: float = 0.50
    prune_start_step: int = 1
    anchor_layers: tuple[int, ...] = ()
    num_anchor_layers: int = 4
    score_mode: Literal["topi_attn_vnorm", "uniform_downsample"] = "topi_attn_vnorm"
    min_keep_per_ref_frac: float = 0.0
    attn_probe_q_chunk: int = 256

    def __post_init__(self) -> None:
        if not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if int(self.prune_start_step) < 0:
            raise ValueError(f"prune_start_step must be >= 0, got {self.prune_start_step}")
        if int(self.num_anchor_layers) < 1:
            raise ValueError(f"num_anchor_layers must be >= 1, got {self.num_anchor_layers}")
        if str(self.score_mode) not in ("topi_attn_vnorm", "uniform_downsample"):
            raise ValueError(f"Unsupported score_mode: {self.score_mode!r}")
        if not (0.0 <= float(self.min_keep_per_ref_frac) <= 1.0):
            raise ValueError(f"min_keep_per_ref_frac must be in [0, 1], got {self.min_keep_per_ref_frac}")
        if int(self.attn_probe_q_chunk) < 1:
            raise ValueError(f"attn_probe_q_chunk must be >= 1, got {self.attn_probe_q_chunk}")
        self.anchor_layers = tuple(int(x) for x in self.anchor_layers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_ratio": float(self.keep_ratio),
            "prune_start_step": int(self.prune_start_step),
            "anchor_layers": [int(x) for x in self.anchor_layers],
            "num_anchor_layers": int(self.num_anchor_layers),
            "score_mode": str(self.score_mode),
            "min_keep_per_ref_frac": float(self.min_keep_per_ref_frac),
            "attn_probe_q_chunk": int(self.attn_probe_q_chunk),
        }


def _ensure_bnhd(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"{name} must be 3D [N, H, D] or 4D [B, N, H, D], got shape {tuple(tensor.shape)}")


def compute_chunked_attn_ref_stats(
    q_tgt: torch.Tensor,
    k_ref: torch.Tensor,
    v_ref: torch.Tensor | None = None,
    *,
    k_non_ref: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    q_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact chunked softmax attention statistics from target queries onto reference keys.

    Normalizes attention probabilities over ``k_all = cat([k_non_ref, k_ref], dim=1)`` in chunks of
    ``q_chunk`` target queries so full ``[B, H, N_tgt, N_all]`` maps are never materialized.

    Returns:
        ``(per_head_mass [H], per_tok_score [N_ref])`` in ``float32`` on ``q_tgt.device``.
    """
    q4 = _ensure_bnhd(q_tgt, "q_tgt")
    kr4 = _ensure_bnhd(k_ref, "k_ref")
    batch, n_tgt, heads, head_dim = q4.shape
    n_ref = int(kr4.shape[1])
    if int(kr4.shape[0]) != batch or int(kr4.shape[2]) != heads or int(kr4.shape[3]) != head_dim:
        raise ValueError(f"k_ref shape {tuple(kr4.shape)} incompatible with q_tgt shape {tuple(q4.shape)}")

    if n_ref == 0:
        return (
            torch.zeros((heads,), dtype=torch.float32, device=q4.device),
            torch.zeros((0,), dtype=torch.float32, device=q4.device),
        )
    if n_tgt == 0:
        return (
            torch.zeros((heads,), dtype=torch.float32, device=q4.device),
            torch.zeros((n_ref,), dtype=torch.float32, device=q4.device),
        )

    if k_non_ref is not None:
        kn4 = _ensure_bnhd(k_non_ref, "k_non_ref")
        if int(kn4.shape[0]) != batch or int(kn4.shape[2]) != heads or int(kn4.shape[3]) != head_dim:
            raise ValueError(f"k_non_ref shape {tuple(kn4.shape)} incompatible with q_tgt shape {tuple(q4.shape)}")
        n_non_ref = int(kn4.shape[1])
        k_all = torch.cat([kn4, kr4], dim=1) if n_non_ref > 0 else kr4
    else:
        n_non_ref = 0
        k_all = kr4

    n_all = n_non_ref + n_ref
    mask_4d: torch.Tensor | None = None
    if key_mask is not None:
        km = key_mask.to(device=q4.device)
        if km.ndim == 2:
            if int(km.shape[0]) != batch:
                raise ValueError(f"key_mask batch {km.shape[0]} != {batch}")
            if int(km.shape[1]) == n_non_ref:
                ref_ones = torch.ones((batch, n_ref), dtype=km.dtype, device=km.device)
                km = torch.cat([km, ref_ones], dim=1)
            elif int(km.shape[1]) != n_all:
                raise ValueError(f"key_mask len {km.shape[1]} != n_non_ref ({n_non_ref}) or n_all ({n_all})")
            mask_4d = km.bool().view(batch, 1, 1, n_all)
        elif km.ndim == 4:
            if int(km.shape[-1]) != n_all:
                raise ValueError(f"4D key_mask last dim {km.shape[-1]} != n_all ({n_all})")
            mask_4d = km
        else:
            raise ValueError(f"Unsupported key_mask ndim={km.ndim}; expected 2 or 4")

    q_bhd = q4.transpose(1, 2).float()  # [B, H, N_tgt, D]
    k_bhd_t = k_all.permute(0, 2, 3, 1).float()  # [B, H, D, N_all]
    scale = 1.0 / math.sqrt(float(head_dim))
    chunk = max(1, int(q_chunk))
    sum_attn_hj = torch.zeros((heads, n_ref), dtype=torch.float32, device=q4.device)

    for s0 in range(0, n_tgt, chunk):
        s1 = min(n_tgt, s0 + chunk)
        logits = torch.matmul(q_bhd[:, :, s0:s1, :], k_bhd_t) * scale
        if mask_4d is not None:
            if mask_4d.dtype == torch.bool:
                m_slice = mask_4d if mask_4d.shape[2] == 1 else mask_4d[:, :, s0:s1, :]
                logits = logits.masked_fill(~m_slice, float("-inf"))
            else:
                m_slice = mask_4d if mask_4d.shape[2] == 1 else mask_4d[:, :, s0:s1, :]
                logits = logits + m_slice.to(dtype=logits.dtype)
        probs = torch.softmax(logits, dim=-1)
        probs_ref = probs[..., n_non_ref:]
        sum_attn_hj += probs_ref.sum(dim=(0, 2))

    mean_attn_hj = sum_attn_hj / float(max(1, batch * n_tgt))
    per_head_mass = mean_attn_hj.sum(dim=-1)

    if v_ref is None:
        per_tok_score = mean_attn_hj.sum(dim=0)
    else:
        vr4 = _ensure_bnhd(v_ref, "v_ref")
        if int(vr4.shape[0]) != batch or int(vr4.shape[1]) != n_ref or int(vr4.shape[2]) != heads:
            raise ValueError(f"v_ref shape {tuple(vr4.shape)} incompatible with k_ref shape {tuple(kr4.shape)}")
        v_norm_hj = vr4.float().norm(dim=-1).mean(dim=0).transpose(0, 1)  # [H, N_ref]
        per_tok_score = (mean_attn_hj * v_norm_hj).sum(dim=0)

    return per_head_mass, per_tok_score


def _apportion_exact_quotas(capacities: Sequence[int], total_budget: int) -> list[int]:
    """Apportion ``total_budget`` across buckets proportionally with exact sum and capacity caps."""
    caps = [max(0, int(c)) for c in capacities]
    tot_cap = sum(caps)
    target = max(0, min(tot_cap, int(total_budget)))
    if target == 0 or tot_cap == 0:
        return [0 for _ in caps]

    ideals = [float(target) * (float(c) / float(tot_cap)) for c in caps]
    quotas = [min(c, int(math.floor(q))) for c, q in zip(caps, ideals)]
    rem = target - sum(quotas)
    if rem > 0:
        order = sorted(
            (i for i, c in enumerate(caps) if quotas[i] < c),
            key=lambda i: (-(ideals[i] - quotas[i]), i),
        )
        for idx in order[:rem]:
            quotas[idx] += 1
    return quotas


def select_topi_keep_indices(
    scores: torch.Tensor,
    keep_ratio: float,
    ref_sizes: Sequence[int],
    *,
    min_keep_per_ref_frac: float = 0.0,
) -> torch.Tensor:
    """Select sorted ascending global reference token indices using ToPi scores."""
    sizes = [max(0, int(s)) for s in ref_sizes]
    total_ref = sum(sizes)
    if scores.ndim != 1 or int(scores.numel()) != total_ref:
        raise ValueError(f"scores must be 1D of length {total_ref}, got shape {tuple(scores.shape)}")
    if total_ref == 0:
        return torch.empty((0,), dtype=torch.long, device=scores.device)

    n_kept = max(1, min(total_ref, int(round(float(keep_ratio) * total_ref))))
    if float(keep_ratio) >= 1.0 or n_kept >= total_ref:
        return torch.arange(total_ref, dtype=torch.long, device=scores.device)

    clean_scores = torch.nan_to_num(scores.float(), nan=-1e30, posinf=1e30, neginf=-1e30)
    min_frac = float(min_keep_per_ref_frac)
    if min_frac <= 0.0:
        _, top_idx = torch.topk(clean_scores, k=n_kept, largest=True, sorted=False)
        sorted_idx, _ = torch.sort(top_idx)
        return sorted_idx.to(dtype=torch.long)

    reserves = [min(sz, int(math.floor(min_frac * sz))) for sz in sizes]
    if sum(reserves) > n_kept:
        reserves = _apportion_exact_quotas(reserves, n_kept)

    selected_mask = torch.zeros((total_ref,), dtype=torch.bool, device=scores.device)
    offset = 0
    for sz, res in zip(sizes, reserves):
        if res > 0 and sz > 0:
            local_top = torch.topk(clean_scores[offset : offset + sz], k=res, largest=True, sorted=False).indices
            selected_mask[offset + local_top] = True
        offset += sz

    rem = n_kept - int(selected_mask.sum().item())
    if rem > 0:
        masked_scores = clean_scores.masked_fill(selected_mask, -1e31)
        extra_idx = torch.topk(masked_scores, k=rem, largest=True, sorted=False).indices
        selected_mask[extra_idx] = True

    return torch.nonzero(selected_mask, as_tuple=False).squeeze(-1).to(dtype=torch.long)


def select_uniform_downsample_indices(
    ref_grids: Sequence[tuple[int, int]],
    keep_ratio: float,
) -> torch.Tensor:
    """Deterministic 2D uniform spatial stride matching the exact ToPi ``n_kept`` token count."""
    grids = [(max(0, int(h)), max(0, int(w))) for h, w in ref_grids]
    sizes = [h * w for h, w in grids]
    total_ref = sum(sizes)
    if total_ref == 0:
        return torch.empty((0,), dtype=torch.long)

    n_kept = max(1, min(total_ref, int(round(float(keep_ratio) * total_ref))))
    if float(keep_ratio) >= 1.0 or n_kept >= total_ref:
        return torch.arange(total_ref, dtype=torch.long)

    quotas = _apportion_exact_quotas(sizes, n_kept)
    parts: list[torch.Tensor] = []
    offset = 0
    for (h, w), sz, q in zip(grids, sizes, quotas):
        if q <= 0 or sz <= 0:
            offset += sz
            continue
        if q >= sz:
            parts.append(offset + torch.arange(sz, dtype=torch.long))
            offset += sz
            continue

        aspect = float(w) / float(max(1, h))
        nr = max(1, min(h, int(round(math.sqrt(float(q) / max(1e-6, aspect))))))
        nc = max(1, min(w, int(math.ceil(float(q) / float(nr)))))
        while nr * nc < q:
            if nc < w and (nr >= h or (float(nc) / float(max(1, nr))) <= aspect):
                nc += 1
            else:
                nr += 1

        rows = [int(math.floor((i + 0.5) * float(h) / float(nr))) for i in range(nr)]
        cols = [int(math.floor((j + 0.5) * float(w) / float(nc))) for j in range(nc)]
        cand = [r * w + c for r in rows for c in cols]
        if len(cand) > q:
            picked = [cand[int(math.floor((m + 0.5) * float(len(cand)) / float(q)))] for m in range(q)]
        else:
            picked = cand
        parts.append(offset + torch.tensor(picked, dtype=torch.long))
        offset += sz

    out = torch.cat(parts, dim=0) if parts else torch.empty((0,), dtype=torch.long)
    out_sorted, _ = torch.sort(out)
    return out_sorted


def _resolve_anchor_layers(
    anchor_layers: Sequence[int],
    num_layers: int,
    num_anchor_layers: int,
) -> tuple[int, ...]:
    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    if anchor_layers:
        cleaned = sorted({int(l) for l in anchor_layers})
        for l_idx in cleaned:
            if l_idx < 0 or l_idx >= num_layers:
                raise ValueError(f"anchor layer index {l_idx} out of range [0, {num_layers - 1}]")
        return tuple(cleaned)

    k = max(1, min(num_layers, int(num_anchor_layers)))
    lo = num_layers // 4
    hi = max(lo, (3 * num_layers) // 4 - 1)
    if (hi - lo + 1) < k:
        lo, hi = 0, num_layers - 1
    span = hi - lo + 1
    chosen = sorted({lo + int(math.floor((i + 0.5) * float(span) / float(k))) for i in range(k)})
    while len(chosen) < k:
        for cand in range(lo, hi + 1):
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) == k:
                    break
        if len(chosen) < k:
            lo, hi = 0, num_layers - 1
            for cand in range(num_layers):
                if cand not in chosen:
                    chosen.append(cand)
                    if len(chosen) == k:
                        break
    return tuple(sorted(chosen[:k]))


def _compute_per_ref_kept_counts(keep_indices: torch.Tensor, ref_sizes: Sequence[int]) -> list[int]:
    counts: list[int] = []
    offset = 0
    for sz in ref_sizes:
        sz_i = int(sz)
        if sz_i <= 0 or keep_indices.numel() == 0:
            counts.append(0)
        else:
            cnt = int(((keep_indices >= offset) & (keep_indices < offset + sz_i)).sum().item())
            counts.append(cnt)
        offset += sz_i
    return counts


# ---------------------------------------------------------------------------
# FLUX.2 Probe & Calibration / Execution
# ---------------------------------------------------------------------------


class _Flux2ToPiDualProbeProcessor:
    """Dual-stream FLUX.2 attention processor measuring ToPi stats without materializing full maps."""

    def __init__(self, layer_idx: int, orig_proc: Any, state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Any:
        if not self.state.get("active", True) or encoder_hidden_states is None:
            return self.orig_proc(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)

        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb

        query, key, value, enc_q, enc_k, enc_v = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.added_kv_proj_dim is not None:
            enc_q = attn.norm_added_q(enc_q.unflatten(-1, (attn.heads, -1)))
            enc_k = attn.norm_added_k(enc_k.unflatten(-1, (attn.heads, -1)))
            enc_v = enc_v.unflatten(-1, (attn.heads, -1))
            query = torch.cat([enc_q, query], dim=1)
            key = torch.cat([enc_k, key], dim=1)
            value = torch.cat([enc_v, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        n_txt = int(encoder_hidden_states.shape[1])
        n_noisy = int(self.state["n_noisy"])
        n_ref = int(self.state["n_ref"])
        if n_ref > 0 and int(hidden_states.shape[1]) == n_noisy + n_ref:
            q_tgt = query[:, n_txt : n_txt + n_noisy]
            k_non_ref = key[:, : n_txt + n_noisy]
            k_ref = key[:, n_txt + n_noisy :]
            v_ref = value[:, n_txt + n_noisy :] if self.state.get("compute_token_scores", False) else None
            head_mass, tok_score = compute_chunked_attn_ref_stats(
                q_tgt,
                k_ref,
                v_ref,
                k_non_ref=k_non_ref,
                key_mask=attention_mask,
                q_chunk=int(self.state.get("q_chunk", 256)),
            )
            self.state["layer_sensitivity"][self.layer_idx] = float(head_mass.mean().item())
            if self.state.get("compute_token_scores", False):
                acc = self.state["token_scores"]
                score_cpu = tok_score.detach().float()
                self.state["token_scores"] = score_cpu if acc is None else (acc + score_cpu.to(acc.device))

        out = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(query.dtype)
        enc_out, img_out = out.split_with_sizes([n_txt, out.shape[1] - n_txt], dim=1)
        enc_out = attn.to_add_out(enc_out)
        img_out = attn.to_out[0](img_out)
        img_out = attn.to_out[1](img_out)
        return img_out, enc_out


class _Flux2ToPiSingleProbeProcessor:
    """Single-stream FLUX.2 attention processor measuring ToPi stats without materializing full maps."""

    def __init__(self, layer_idx: int, orig_proc: Any, state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if not self.state.get("active", True):
            return self.orig_proc(attn, hidden_states, attention_mask, image_rotary_emb)

        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb

        proj = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden = torch.split(
            proj, [3 * int(attn.inner_dim), int(attn.mlp_hidden_dim) * int(attn.mlp_mult_factor)], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        n_txt = int(self.state["n_txt"])
        n_noisy = int(self.state["n_noisy"])
        n_ref = int(self.state["n_ref"])
        if n_ref > 0 and int(hidden_states.shape[1]) == n_txt + n_noisy + n_ref:
            q_tgt = query[:, n_txt : n_txt + n_noisy]
            k_non_ref = key[:, : n_txt + n_noisy]
            k_ref = key[:, n_txt + n_noisy :]
            v_ref = value[:, n_txt + n_noisy :] if self.state.get("compute_token_scores", False) else None
            head_mass, tok_score = compute_chunked_attn_ref_stats(
                q_tgt,
                k_ref,
                v_ref,
                k_non_ref=k_non_ref,
                key_mask=attention_mask,
                q_chunk=int(self.state.get("q_chunk", 256)),
            )
            self.state["layer_sensitivity"][self.layer_idx] = float(head_mass.mean().item())
            if self.state.get("compute_token_scores", False):
                acc = self.state["token_scores"]
                score_cpu = tok_score.detach().float()
                self.state["token_scores"] = score_cpu if acc is None else (acc + score_cpu.to(acc.device))

        out = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(query.dtype)
        mlp_hidden = attn.mlp_act_fn(mlp_hidden)
        out = torch.cat([out, mlp_hidden], dim=-1)
        return attn.to_out(out)


@contextlib.contextmanager
def install_flux2_topi_probe(
    model: Any,
    *,
    n_txt: int,
    n_noisy: int,
    n_ref: int,
    target_layers: Sequence[int] | None = None,
    compute_token_scores: bool = False,
    q_chunk: int = 256,
    active: bool = True,
):
    """Context manager installing non-invasive ToPi attention probes on ``Flux2Transformer2DModel``."""
    num_dual = len(model.transformer_blocks)
    num_single = len(model.single_transformer_blocks)
    total_layers = num_dual + num_single
    watch = set(range(total_layers)) if target_layers is None else {int(l) for l in target_layers}
    for l_idx in watch:
        if l_idx < 0 or l_idx >= total_layers:
            raise ValueError(f"FLUX.2 target layer {l_idx} out of range [0, {total_layers - 1}]")

    state: dict[str, Any] = {
        "active": bool(active),
        "n_txt": int(n_txt),
        "n_noisy": int(n_noisy),
        "n_ref": int(n_ref),
        "compute_token_scores": bool(compute_token_scores),
        "q_chunk": int(q_chunk),
        "layer_sensitivity": {},
        "token_scores": None,
    }
    saved_dual: list[tuple[Any, Any]] = []
    saved_single: list[tuple[Any, Any]] = []
    for li, blk in enumerate(model.transformer_blocks):
        if li in watch:
            saved_dual.append((blk, blk.attn.processor))
            blk.attn.processor = _Flux2ToPiDualProbeProcessor(li, blk.attn.processor, state)
    for si, sblk in enumerate(model.single_transformer_blocks):
        l_idx = num_dual + si
        if l_idx in watch:
            saved_single.append((sblk, sblk.attn.processor))
            sblk.attn.processor = _Flux2ToPiSingleProbeProcessor(l_idx, sblk.attn.processor, state)
    try:
        yield state
    finally:
        for blk, orig_p in saved_dual:
            blk.attn.processor = orig_p
        for sblk, orig_p in saved_single:
            sblk.attn.processor = orig_p


@torch.no_grad()
def measure_flux2_layer_sensitivities(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    img_ids: torch.Tensor,
    txt_ids: torch.Tensor,
    n_noisy: int,
    guidance: torch.Tensor | None = None,
    num_anchor_layers: int = 4,
    q_chunk: int = 256,
) -> dict[str, Any]:
    """Measure Stage-1 per-layer sensitivity ``S^(l)`` on a ``Flux2Transformer2DModel``."""
    n_txt = int(encoder_hidden_states.shape[1])
    total_img = int(hidden_states.shape[1])
    n_ref = total_img - int(n_noisy)
    if n_ref <= 0:
        raise ValueError(f"Expected total_img > n_noisy, got total_img={total_img}, n_noisy={n_noisy}")

    num_layers = len(model.transformer_blocks) + len(model.single_transformer_blocks)
    with install_flux2_topi_probe(
        model,
        n_txt=n_txt,
        n_noisy=int(n_noisy),
        n_ref=n_ref,
        target_layers=None,
        compute_token_scores=False,
        q_chunk=q_chunk,
        active=True,
    ) as probe:
        model(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
            return_dict=False,
        )

    sens = [float(probe["layer_sensitivity"].get(l_idx, 0.0)) for l_idx in range(num_layers)]
    k = max(1, min(num_layers, int(num_anchor_layers)))
    ranked = sorted(range(num_layers), key=lambda idx: (-sens[idx], idx))[:k]
    return {
        "layer_sensitivity": sens,
        "anchor_layers": sorted(ranked),
        "num_layers": num_layers,
    }


def _prepare_flux2_inputs(
    pipe: Any,
    *,
    images: Sequence[Image.Image],
    prompt: str,
    seed: int,
    num_inference_steps: int,
    resolution_mode: str,
) -> dict[str, Any]:
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    dev = pipe._execution_device
    req_t0 = time.perf_counter()

    t_pre0 = time.perf_counter()
    for img in images:
        pipe.image_processor.check_image_input(img)
    multiple_of = int(pipe.vae_scale_factor) * 2
    mode = str(resolution_mode).strip().lower()
    if mode not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")

    if mode == "native":
        width, height = resolve_native_canvas(images, multiple_of=multiple_of, max_area=None)
    else:
        res = max(multiple_of, (int(mode) // multiple_of) * multiple_of)
        width, height = res, res

    target_dims: list[tuple[int, int]] = []
    pre_tensors: list[torch.Tensor] = []
    for img in images:
        iw, ih = img.size
        if mode == "native":
            nw, nh = align_native_wh(iw, ih, multiple_of=multiple_of, max_area=None)
            img_r = img if (nw, nh) == (iw, ih) else img.resize((nw, nh), Image.Resampling.LANCZOS)
            iw, ih = nw, nh
        else:
            if iw * ih > 1024 * 1024:
                img_r = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
                iw, ih = img_r.size
            else:
                img_r = img
            iw = max(multiple_of, (iw // multiple_of) * multiple_of)
            ih = max(multiple_of, (ih // multiple_of) * multiple_of)
        target_dims.append((ih, iw))
        pre_tensors.append(pipe.image_processor.preprocess(img_r, height=ih, width=iw, resize_mode="crop"))
    preprocess_s = time.perf_counter() - t_pre0

    gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(seed))
    t_vae0 = time.perf_counter()
    packed_refs: list[torch.Tensor] = []
    ref_ids_list: list[torch.Tensor] = []
    ref_grids: list[tuple[int, int]] = []
    for k, img_t in enumerate(pre_tensors):
        lat_4d = pipe._encode_vae_image(image=img_t.to(device=dev, dtype=pipe.vae.dtype), generator=gen)
        _, _, h_lat, w_lat = lat_4d.shape
        packed_refs.append(pipe._pack_latents(lat_4d))  # [1, L_k, C]
        t_coord = torch.tensor([10 + 10 * k], dtype=torch.long)
        x_ids = torch.cartesian_prod(t_coord, torch.arange(h_lat), torch.arange(w_lat), torch.arange(1))
        ref_ids_list.append(x_ids.unsqueeze(0).to(dev))
        ref_grids.append((int(h_lat), int(w_lat)))
    vae_encode_s = time.perf_counter() - t_vae0

    t_txt0 = time.perf_counter()
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        device=dev,
        num_images_per_prompt=1,
        max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27),
    )
    text_encode_s = time.perf_counter() - t_txt0

    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=dev,
        generator=gen,
        latents=None,
    )
    n_steps = int(num_inference_steps)
    sigmas = np.linspace(1.0, 1.0 / n_steps, n_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = int(latents.shape[1])
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=n_steps)
    timesteps, n_steps = retrieve_timesteps(pipe.scheduler, n_steps, dev, sigmas=sigmas, mu=mu)
    pipe.scheduler.set_begin_index(0)
    frontend_s = time.perf_counter() - req_t0

    lat_ids_3d = latent_ids if latent_ids.ndim == 3 else latent_ids.unsqueeze(0)
    txt_ids_3d = text_ids if text_ids.ndim == 3 else text_ids.unsqueeze(0)
    packed_ref_concat = torch.cat(packed_refs, dim=1) if packed_refs else latents[:, :0, :]
    ref_ids_concat = torch.cat(ref_ids_list, dim=1) if ref_ids_list else lat_ids_3d[:, :0, :]

    return {
        "dev": dev,
        "req_t0": req_t0,
        "height": int(height),
        "width": int(width),
        "multiple_of": int(multiple_of),
        "target_dims": target_dims,
        "ref_grids": ref_grids,
        "ref_sizes": [gh * gw for gh, gw in ref_grids],
        "packed_ref_concat": packed_ref_concat,
        "ref_ids_concat": ref_ids_concat,
        "prompt_embeds": prompt_embeds,
        "txt_ids_3d": txt_ids_3d,
        "latents": latents,
        "latent_ids": latent_ids,
        "lat_ids_3d": lat_ids_3d,
        "timesteps": timesteps,
        "n_steps": int(n_steps),
        "preprocess_s": preprocess_s,
        "vae_encode_s": vae_encode_s,
        "text_encode_s": text_encode_s,
        "frontend_s": frontend_s,
    }


@torch.no_grad()
def calibrate_flux2_topi_anchors(
    pipe: Any,
    cases: Sequence[dict[str, Any]],
    *,
    num_anchor_layers: int = 4,
    resolution_mode: str = "native",
    num_inference_steps: int = 4,
    seed: int = 0,
    probe_step: int = 0,
    q_chunk: int = 256,
) -> dict[str, Any]:
    """Stage-1 offline ToPi calibration on ``Cal12`` cases for FLUX.2-klein-4B."""
    if not cases:
        raise ValueError("calibrate_flux2_topi_anchors requires at least one calibration case")
    num_layers = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    sens_sum = [0.0 for _ in range(num_layers)]
    case_keys: list[str] = []

    for c_idx, case in enumerate(cases):
        case_keys.append(str(case.get("key", c_idx)))
        imgs, _, _, _, _ = resolve_case_images_for_mode(
            case, resolution_mode=resolution_mode, multiple_of=int(pipe.vae_scale_factor) * 2
        )
        prep = _prepare_flux2_inputs(
            pipe,
            images=imgs,
            prompt=str(case["prompt"]),
            seed=int(seed),
            num_inference_steps=int(num_inference_steps),
            resolution_mode=resolution_mode,
        )
        latents = prep["latents"]
        timesteps = prep["timesteps"]
        n_steps = prep["n_steps"]
        p_step = max(0, min(n_steps - 1, int(probe_step)))
        n_noisy = int(latents.shape[1])
        n_ref = int(prep["packed_ref_concat"].shape[1])
        n_txt = int(prep["prompt_embeds"].shape[1])
        full_img_ids = torch.cat([prep["lat_ids_3d"], prep["ref_ids_concat"]], dim=1)

        for step_i, t in enumerate(timesteps):
            model_inp = torch.cat([latents, prep["packed_ref_concat"]], dim=1).to(pipe.transformer.dtype)
            ts = t.expand(latents.shape[0]).to(latents.dtype)
            if step_i == p_step:
                with install_flux2_topi_probe(
                    pipe.transformer,
                    n_txt=n_txt,
                    n_noisy=n_noisy,
                    n_ref=n_ref,
                    target_layers=None,
                    compute_token_scores=False,
                    q_chunk=q_chunk,
                    active=True,
                ) as probe:
                    pipe.transformer(
                        hidden_states=model_inp,
                        timestep=ts / 1000.0,
                        guidance=None,
                        encoder_hidden_states=prep["prompt_embeds"],
                        txt_ids=prep["txt_ids_3d"],
                        img_ids=full_img_ids,
                        return_dict=False,
                    )
                for l_idx in range(num_layers):
                    sens_sum[l_idx] += float(probe["layer_sensitivity"].get(l_idx, 0.0))
                break
            noise_pred = pipe.transformer(
                hidden_states=model_inp,
                timestep=ts / 1000.0,
                guidance=None,
                encoder_hidden_states=prep["prompt_embeds"],
                txt_ids=prep["txt_ids_3d"],
                img_ids=full_img_ids,
                return_dict=False,
            )[0][:, :n_noisy]
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    mean_sens = [val / float(len(cases)) for val in sens_sum]
    k = max(1, min(num_layers, int(num_anchor_layers)))
    ranked = sorted(range(num_layers), key=lambda idx: (-mean_sens[idx], idx))[:k]
    return {
        "model": "flux2",
        "num_cases": len(cases),
        "resolution_mode": str(resolution_mode),
        "probe_step": int(probe_step),
        "num_layers": num_layers,
        "num_anchor_layers": int(num_anchor_layers),
        "anchor_layers": sorted(ranked),
        "layer_sensitivity": mean_sens,
        "per_case_keys": case_keys,
    }


@torch.no_grad()
def run_flux2_topi(
    pipe: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    seed: int = 0,
    cfg_spec: ToPiConfig,
    num_inference_steps: int = 4,
    resolution_mode: str = "native",
) -> dict[str, Any]:
    """Run ToPi (or matched-budget Uniform-Downsample control) with physical slicing on FLUX.2-klein-4B."""
    del image_hashes
    dev = pipe._execution_device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    prep = _prepare_flux2_inputs(
        pipe,
        images=images,
        prompt=prompt,
        seed=seed,
        num_inference_steps=num_inference_steps,
        resolution_mode=resolution_mode,
    )
    latents = prep["latents"]
    timesteps = prep["timesteps"]
    n_steps = prep["n_steps"]
    n_noisy = int(latents.shape[1])
    n_txt = int(prep["prompt_embeds"].shape[1])
    ref_sizes: list[int] = prep["ref_sizes"]
    ref_grids: list[tuple[int, int]] = prep["ref_grids"]
    total_ref = sum(ref_sizes)
    num_layers = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    anchor_layers = _resolve_anchor_layers(cfg_spec.anchor_layers, num_layers, cfg_spec.num_anchor_layers)

    if cfg_spec.score_mode == "uniform_downsample":
        effective_prune_start = int(cfg_spec.prune_start_step)
        probe_step = -1
        keep_indices = select_uniform_downsample_indices(ref_grids, cfg_spec.keep_ratio)
    else:
        effective_prune_start = max(1, int(cfg_spec.prune_start_step)) if total_ref > 0 else n_steps
        probe_step = max(0, min(n_steps - 1, effective_prune_start - 1))
        keep_indices = None

    full_img_ids = torch.cat([prep["lat_ids_3d"], prep["ref_ids_concat"]], dim=1)
    kept_ref_latents: torch.Tensor | None = None
    kept_img_ids: torch.Tensor | None = None
    if keep_indices is not None and total_ref > 0:
        idx_dev = keep_indices.to(device=dev)
        kept_ref_latents = prep["packed_ref_concat"][:, idx_dev, :]
        kept_img_ids = torch.cat([prep["lat_ids_3d"], prep["ref_ids_concat"][:, idx_dev, :]], dim=1)

    probe_score_s = 0.0
    did_probe = False
    full_steps_n = 0
    pruned_steps_n = 0
    min_img_seq_seen = n_noisy + total_ref
    max_img_seq_seen = 0
    probed_layers_ok = cfg_spec.score_mode == "uniform_downsample"
    scores_valid = cfg_spec.score_mode == "uniform_downsample"

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_den0 = time.perf_counter()

    for step_i, t in enumerate(timesteps):
        use_pruned = step_i >= effective_prune_start and total_ref > 0 and kept_ref_latents is not None
        if use_pruned:
            assert kept_ref_latents is not None and kept_img_ids is not None
            model_inp = torch.cat([latents, kept_ref_latents], dim=1).to(pipe.transformer.dtype)
            cur_img_ids = kept_img_ids
            pruned_steps_n += 1
        else:
            model_inp = torch.cat([latents, prep["packed_ref_concat"]], dim=1).to(pipe.transformer.dtype)
            cur_img_ids = full_img_ids
            full_steps_n += 1

        cur_len = int(model_inp.shape[1])
        min_img_seq_seen = min(min_img_seq_seen, cur_len)
        max_img_seq_seen = max(max_img_seq_seen, cur_len)
        ts = t.expand(latents.shape[0]).to(latents.dtype)

        if step_i == probe_step and keep_indices is None and total_ref > 0:
            did_probe = True
            t_p0 = time.perf_counter()
            with install_flux2_topi_probe(
                pipe.transformer,
                n_txt=n_txt,
                n_noisy=n_noisy,
                n_ref=total_ref,
                target_layers=anchor_layers,
                compute_token_scores=True,
                q_chunk=cfg_spec.attn_probe_q_chunk,
                active=True,
            ) as probe:
                noise_pred = pipe.transformer(
                    hidden_states=model_inp,
                    timestep=ts / 1000.0,
                    guidance=None,
                    encoder_hidden_states=prep["prompt_embeds"],
                    txt_ids=prep["txt_ids_3d"],
                    img_ids=cur_img_ids,
                    return_dict=False,
                )[0][:, :n_noisy]
            tok_scores = probe["token_scores"]
            probed_layers_ok = len(probe["layer_sensitivity"]) == len(anchor_layers)
            if tok_scores is None or int(tok_scores.numel()) != total_ref:
                raise RuntimeError(f"FLUX.2 ToPi probe produced invalid token_scores: {tok_scores}")
            scores_valid = bool(torch.isfinite(tok_scores).all().item())
            keep_indices = select_topi_keep_indices(
                tok_scores.cpu(),
                cfg_spec.keep_ratio,
                ref_sizes,
                min_keep_per_ref_frac=cfg_spec.min_keep_per_ref_frac,
            )
            idx_dev = keep_indices.to(device=dev)
            kept_ref_latents = prep["packed_ref_concat"][:, idx_dev, :]
            kept_img_ids = torch.cat([prep["lat_ids_3d"], prep["ref_ids_concat"][:, idx_dev, :]], dim=1)
            probe_score_s = time.perf_counter() - t_p0
        else:
            noise_pred = pipe.transformer(
                hidden_states=model_inp,
                timestep=ts / 1000.0,
                guidance=None,
                encoder_hidden_states=prep["prompt_embeds"],
                txt_ids=prep["txt_ids_3d"],
                img_ids=cur_img_ids,
                return_dict=False,
            )[0][:, :n_noisy]

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    denoise_s = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    unpacked = pipe._unpack_latents_with_ids(latents, prep["latent_ids"])
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked.device, unpacked.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        unpacked.device, unpacked.dtype
    )
    unpacked = pipe._unpatchify_latents(unpacked * bn_std + bn_mean)
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0]
    out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    vae_decode_s = time.perf_counter() - t_dec0
    total_s = time.perf_counter() - prep["req_t0"]

    if keep_indices is None:
        keep_indices = torch.arange(total_ref, dtype=torch.long)
    keep_cpu = keep_indices.detach().cpu()
    kept_ref = int(keep_cpu.numel())
    per_ref_kept = _compute_per_ref_kept_counts(keep_cpu, ref_sizes)

    native_step_macs, _ = estimate_flux2_macs(
        pipe.transformer,
        n_txt=n_txt,
        n_out=n_noisy,
        ref_tokens=[total_ref],
        step_active_refs=[(0,)],
        step_kv_refs=[(0,)],
    )
    pruned_step_macs, _ = estimate_flux2_macs(
        pipe.transformer,
        n_txt=n_txt,
        n_out=n_noisy,
        ref_tokens=[kept_ref],
        step_active_refs=[(0,)],
        step_kv_refs=[(0,)],
    )
    flux2_heads = int(getattr(pipe.transformer.config, "num_attention_heads", 24))
    flux2_head_dim = int(getattr(pipe.transformer.config, "attention_head_dim", 128))
    flux2_inner_dim = int(getattr(pipe.transformer, "inner_dim", flux2_heads * flux2_head_dim))
    if did_probe and cfg_spec.score_mode == "topi_attn_vnorm":
        probe_overhead_macs = int(len(anchor_layers) * 2 * n_noisy * (n_txt + n_noisy + total_ref) * flux2_inner_dim)
    else:
        probe_overhead_macs = 0

    theoretical_native_macs = int(n_steps * native_step_macs)
    theoretical_method_macs = int(
        full_steps_n * native_step_macs + pruned_steps_n * pruned_step_macs + probe_overhead_macs
    )
    mac_speedup = float(theoretical_native_macs) / float(max(1, theoretical_method_macs))

    noisy_h = int(prep["height"]) // int(prep["multiple_of"])
    noisy_w = int(prep["width"]) // int(prep["multiple_of"])
    mechanism_valid = bool(
        probed_layers_ok
        and scores_valid
        and sum(per_ref_kept) == kept_ref
        and (pruned_steps_n == 0 or min_img_seq_seen == n_noisy + kept_ref)
    )

    gc.collect()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": "Uniform-Downsample" if cfg_spec.score_mode == "uniform_downsample" else "ToPi",
        "image": out_img,
        "rgb_sha256": rgb_sha256(out_img),
        "theoretical_native_macs": theoretical_native_macs,
        "theoretical_method_macs": theoretical_method_macs,
        "theoretical_macs_speedup": mac_speedup,
        "topi_stats": {
            "score_mode": str(cfg_spec.score_mode),
            "anchor_layers": list(anchor_layers),
            "total_ref_tokens": int(total_ref),
            "kept_ref_tokens": int(kept_ref),
            "actual_keep_ratio": float(kept_ref / max(1, total_ref)) if total_ref > 0 else 1.0,
            "per_ref_kept_counts": per_ref_kept,
            "prune_start_step": int(effective_prune_start),
            "probe_overhead_macs": int(probe_overhead_macs),
            "mechanism_valid": mechanism_valid,
            "config": cfg_spec.to_dict(),
        },
        "action_audit": {
            "n_full_steps": int(full_steps_n),
            "n_pruned_steps": int(pruned_steps_n),
            "n_full_calls": int(full_steps_n),
            "n_pruned_calls": int(pruned_steps_n),
            "probe_step": int(probe_step) if probe_step >= 0 else None,
            "effective_prune_start_step": int(effective_prune_start),
            "expected_sliced_seq_len": int(n_noisy + kept_ref),
            "observed_min_img_seq_len": int(min_img_seq_seen),
            "observed_max_img_seq_len": int(max_img_seq_seen),
        },
        "timings": {
            "preprocess_s": prep["preprocess_s"],
            "vae_encode_s": prep["vae_encode_s"],
            "qwen3_text_encode_s": prep["text_encode_s"],
            "frontend_s": prep["frontend_s"],
            "probe_score_s": probe_score_s,
            "denoise_s": denoise_s,
            "vae_decode_s": vae_decode_s,
            "total_request_s": total_s,
        },
        "geometry": {
            "resolution_mode": str(resolution_mode),
            "target_hw": [int(prep["height"]), int(prep["width"])],
            "ref_hw": [[int(h), int(w)] for h, w in prep["target_dims"]],
            "ref_latent_grids": [[int(gh), int(gw)] for gh, gw in ref_grids],
            "noisy_latent_grid": [int(noisy_h), int(noisy_w)],
        },
        "peak_vram_mib": peak_vram_mib,
    }


# ---------------------------------------------------------------------------
# Qwen Probe, Physical Slicing Hook, Calibration & Execution
# ---------------------------------------------------------------------------


class _QwenToPiProbeProcessor:
    """Qwen double-stream attention processor measuring ToPi stats with chunked QxK softmax."""

    def __init__(self, layer_idx: int, orig_proc: Any, state: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.orig_proc = orig_proc
        self.state = state
        self._attention_backend = getattr(orig_proc, "_attention_backend", None)
        self._parallel_config = getattr(orig_proc, "_parallel_config", None)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Any:
        if not self.state.get("active", True) or encoder_hidden_states is None:
            return self.orig_proc(
                attn,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
            )

        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

        seq_txt = int(encoder_hidden_states.shape[1])
        img_query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        img_key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        img_value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        txt_query = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
        txt_key = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
        txt_value = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
            txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)

        n_noisy = int(self.state["n_noisy"])
        n_ref = int(self.state["n_ref"])
        if n_ref > 0 and int(hidden_states.shape[1]) == n_noisy + n_ref:
            q_tgt = img_query[:, :n_noisy]
            k_non_ref = torch.cat([txt_key, img_key[:, :n_noisy]], dim=1)
            k_ref = img_key[:, n_noisy:]
            v_ref = img_value[:, n_noisy:] if self.state.get("compute_token_scores", False) else None
            head_mass, tok_score = compute_chunked_attn_ref_stats(
                q_tgt,
                k_ref,
                v_ref,
                k_non_ref=k_non_ref,
                key_mask=attention_mask,
                q_chunk=int(self.state.get("q_chunk", 256)),
            )
            self.state["layer_sensitivity"][self.layer_idx] = float(head_mass.mean().item())
            if self.state.get("compute_token_scores", False):
                acc = self.state["token_scores"]
                score_cpu = tok_score.detach().float()
                self.state["token_scores"] = score_cpu if acc is None else (acc + score_cpu.to(acc.device))

        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)

        joint_out = dispatch_attention_fn(
            joint_query,
            joint_key,
            joint_value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        joint_out = joint_out.flatten(2, 3).to(joint_query.dtype)
        txt_out = joint_out[:, :seq_txt, :]
        img_out = joint_out[:, seq_txt:, :]

        img_out = attn.to_out[0](img_out.contiguous())
        if len(attn.to_out) > 1:
            img_out = attn.to_out[1](img_out)
        txt_out = attn.to_add_out(txt_out.contiguous())
        return img_out, txt_out


@contextlib.contextmanager
def install_qwen_topi_probe(
    model: Any,
    *,
    n_noisy: int,
    n_ref: int,
    target_layers: Sequence[int] | None = None,
    compute_token_scores: bool = False,
    q_chunk: int = 256,
    active: bool = True,
):
    """Context manager installing non-invasive ToPi attention probes on ``QwenImageTransformer2DModel``."""
    num_layers = len(model.transformer_blocks)
    watch = set(range(num_layers)) if target_layers is None else {int(l) for l in target_layers}
    for l_idx in watch:
        if l_idx < 0 or l_idx >= num_layers:
            raise ValueError(f"Qwen target layer {l_idx} out of range [0, {num_layers - 1}]")

    state: dict[str, Any] = {
        "active": bool(active),
        "n_noisy": int(n_noisy),
        "n_ref": int(n_ref),
        "compute_token_scores": bool(compute_token_scores),
        "q_chunk": int(q_chunk),
        "layer_sensitivity": {},
        "token_scores": None,
    }
    saved_procs: list[tuple[Any, Any]] = []
    for li, blk in enumerate(model.transformer_blocks):
        if li in watch:
            saved_procs.append((blk, blk.attn.processor))
            blk.attn.processor = _QwenToPiProbeProcessor(li, blk.attn.processor, state)
    try:
        yield state
    finally:
        for blk, orig_p in saved_procs:
            blk.attn.processor = orig_p


@contextlib.contextmanager
def install_qwen_topi_slice_hook(
    model: Any,
    *,
    n_noisy: int,
    keep_indices: torch.Tensor,
    full_img_shapes: Any,
):
    """Instance-local wrapper slicing Qwen ``pos_embed`` RoPE and ``modulate_index`` for kept refs."""
    n_noisy_i = int(n_noisy)
    keep_cpu = keep_indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    img_keep_cpu = torch.cat([torch.arange(n_noisy_i, dtype=torch.long), n_noisy_i + keep_cpu], dim=0)
    expected_img_len = int(img_keep_cpu.numel())
    shapes_b0 = full_img_shapes[0] if isinstance(full_img_shapes[0], list) else full_img_shapes
    full_img_len = sum(int(math.prod(s)) for s in shapes_b0)
    if full_img_len < n_noisy_i:
        raise ValueError(f"full_img_shapes total {full_img_len} < n_noisy {n_noisy_i}")

    orig_pos_embed_forward = model.pos_embed.forward

    def wrapped_pos_embed_forward(_self_pe: Any, video_fhw: Any, *args: Any, **kwargs: Any):
        del video_fhw
        vid_freqs, txt_freqs = orig_pos_embed_forward(full_img_shapes, *args, **kwargs)
        if int(vid_freqs.shape[0]) != full_img_len:
            raise ValueError(f"pos_embed produced {vid_freqs.shape[0]} freqs != full_img_len {full_img_len}")
        idx = img_keep_cpu.to(device=vid_freqs.device)
        return vid_freqs[idx], txt_freqs

    saved_blocks: list[tuple[Any, Any]] = []

    def make_block_forward(orig_fn: Any):
        def wrapped_block_forward(
            _self_blk: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_mask: torch.Tensor,
            temb: torch.Tensor,
            image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
            modulate_index: torch.Tensor | None = None,
        ):
            eff_mod_idx = modulate_index
            if eff_mod_idx is not None:
                if int(eff_mod_idx.shape[1]) == full_img_len and int(hidden_states.shape[1]) == expected_img_len:
                    eff_mod_idx = eff_mod_idx[:, img_keep_cpu.to(device=eff_mod_idx.device)]
                elif int(eff_mod_idx.shape[1]) != int(hidden_states.shape[1]):
                    raise ValueError(
                        f"modulate_index len {eff_mod_idx.shape[1]} != hidden_states len {hidden_states.shape[1]}"
                    )
            return orig_fn(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
                modulate_index=eff_mod_idx,
            )

        return wrapped_block_forward

    model.pos_embed.forward = types.MethodType(wrapped_pos_embed_forward, model.pos_embed)
    for blk in model.transformer_blocks:
        saved_blocks.append((blk, blk.forward))
        blk.forward = types.MethodType(make_block_forward(blk.forward), blk)
    try:
        yield
    finally:
        model.pos_embed.forward = orig_pos_embed_forward
        for blk, orig_fn in saved_blocks:
            blk.forward = orig_fn


@torch.no_grad()
def run_qwen_topi_step_wrapper(
    model: Any,
    *,
    noisy_latents: torch.Tensor,
    image_latents: torch.Tensor | None,
    keep_indices: torch.Tensor | None,
    full_img_shapes: Any,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None = None,
    timestep: torch.Tensor,
    guidance: torch.Tensor | None = None,
    attention_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Execute one Qwen forward pass with physical reference slicing + exact RoPE/modulate_index."""
    n_noisy = int(noisy_latents.shape[1])
    if image_latents is None or int(image_latents.shape[1]) == 0:
        out = model(
            hidden_states=noisy_latents,
            timestep=timestep,
            guidance=guidance,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            img_shapes=full_img_shapes,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
        return out[:, :n_noisy]

    if keep_indices is None:
        model_inp = torch.cat([noisy_latents, image_latents], dim=1)
        out = model(
            hidden_states=model_inp,
            timestep=timestep,
            guidance=guidance,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            img_shapes=full_img_shapes,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
        return out[:, :n_noisy]

    idx_dev = keep_indices.to(device=image_latents.device, dtype=torch.long)
    kept_ref = image_latents[:, idx_dev, :]
    model_inp = torch.cat([noisy_latents, kept_ref], dim=1)
    with install_qwen_topi_slice_hook(
        model,
        n_noisy=n_noisy,
        keep_indices=idx_dev,
        full_img_shapes=full_img_shapes,
    ):
        out = model(
            hidden_states=model_inp,
            timestep=timestep,
            guidance=guidance,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            img_shapes=full_img_shapes,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
    return out[:, :n_noisy]


@torch.no_grad()
def measure_qwen_layer_sensitivities(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    img_shapes: list[Any],
    n_noisy: int,
    encoder_hidden_states_mask: torch.Tensor | None = None,
    guidance: torch.Tensor | None = None,
    num_anchor_layers: int = 6,
    q_chunk: int = 256,
) -> dict[str, Any]:
    """Measure Stage-1 per-layer sensitivity ``S^(l)`` on a ``QwenImageTransformer2DModel``."""
    total_img = int(hidden_states.shape[1])
    n_ref = total_img - int(n_noisy)
    if n_ref <= 0:
        raise ValueError(f"Expected total_img > n_noisy, got total_img={total_img}, n_noisy={n_noisy}")

    num_layers = len(model.transformer_blocks)
    with install_qwen_topi_probe(
        model,
        n_noisy=int(n_noisy),
        n_ref=n_ref,
        target_layers=None,
        compute_token_scores=False,
        q_chunk=q_chunk,
        active=True,
    ) as probe:
        model(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            timestep=timestep,
            img_shapes=img_shapes,
            guidance=guidance,
            return_dict=False,
        )

    sens = [float(probe["layer_sensitivity"].get(l_idx, 0.0)) for l_idx in range(num_layers)]
    k = max(1, min(num_layers, int(num_anchor_layers)))
    ranked = sorted(range(num_layers), key=lambda idx: (-sens[idx], idx))[:k]
    return {
        "layer_sensitivity": sens,
        "anchor_layers": sorted(ranked),
        "num_layers": num_layers,
    }


def _prepare_qwen_inputs(
    rt: Any,
    *,
    images: Sequence[Image.Image],
    prompt: str,
    negative_prompt: str | None,
    seed: int,
    resolution_mode: str,
    steps: int | None,
) -> dict[str, Any]:
    from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as qwen_mod

    pipe = rt.pipe
    model = rt.model
    dev = pipe._execution_device
    req_t0 = time.perf_counter()

    t_pre0 = time.perf_counter()
    multiple_of = int(pipe.vae_scale_factor) * 2
    mode = str(resolution_mode).strip().lower()
    if mode not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")

    if mode == "native":
        nat_w, nat_h = resolve_native_canvas(images, multiple_of=32, max_area=None)
        width = max(multiple_of, (int(nat_w) // multiple_of) * multiple_of)
        height = max(multiple_of, (int(nat_h) // multiple_of) * multiple_of)
        vae_area = int(height) * int(width)
    else:
        res = max(multiple_of, (int(mode) // multiple_of) * multiple_of)
        width, height = res, res
        vae_area = int(height) * int(width)

    condition_images: list[Image.Image] = []
    vae_tensors: list[torch.Tensor] = []
    vae_image_sizes: list[tuple[int, int]] = []
    for img in images:
        iw, ih = img.size
        cw, ch = _calculate_dimensions(qwen_mod.CONDITION_IMAGE_SIZE, iw / ih)
        if mode == "native":
            vw, vh = align_native_wh(iw, ih, multiple_of=32, max_area=None)
        else:
            vw, vh = _calculate_dimensions(vae_area, iw / ih)
        condition_images.append(pipe.image_processor.resize(img, ch, cw))
        vae_image_sizes.append((int(vw), int(vh)))
        vae_tensors.append(pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2))
    preprocess_s = time.perf_counter() - t_pre0

    t_enc0 = time.perf_counter()
    do_true_cfg = float(getattr(rt, "cfg", 4.0)) > 1.0 and negative_prompt is not None
    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        image=condition_images,
        prompt=prompt,
        device=dev,
        num_images_per_prompt=1,
        max_sequence_length=1024,
    )
    if do_true_cfg:
        negative_prompt_embeds, negative_prompt_embeds_mask = pipe.encode_prompt(
            image=condition_images,
            prompt=negative_prompt,
            device=dev,
            num_images_per_prompt=1,
            max_sequence_length=1024,
        )
    else:
        negative_prompt_embeds, negative_prompt_embeds_mask = None, None
    encode_prompt_s = time.perf_counter() - t_enc0

    t_vae0 = time.perf_counter()
    dtype = prompt_embeds.dtype
    generator = torch.Generator("cpu").manual_seed(int(seed))
    num_channels_latents = int(model.config.in_channels) // 4
    latents, image_latents = pipe.prepare_latents(
        vae_tensors, 1, num_channels_latents, height, width, dtype, dev, generator, None
    )
    vae_encode_s = time.perf_counter() - t_vae0

    n_steps = int(steps) if steps is not None else int(getattr(rt, "steps", None) or TOTAL_STEPS)
    full_img_shapes = [
        [
            (1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2),
            *[(1, vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2) for vw, vh in vae_image_sizes],
        ]
    ]
    sigmas = np.linspace(1.0, 1.0 / n_steps, n_steps)
    mu = qwen_mod.calculate_shift(
        latents.shape[1],
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = qwen_mod.retrieve_timesteps(pipe.scheduler, n_steps, dev, sigmas=sigmas, mu=mu)
    pipe._num_timesteps = len(timesteps)
    pipe.scheduler.set_begin_index(0)
    frontend_s = time.perf_counter() - req_t0

    ref_grids = [(vh // pipe.vae_scale_factor // 2, vw // pipe.vae_scale_factor // 2) for vw, vh in vae_image_sizes]
    ref_sizes = [gh * gw for gh, gw in ref_grids]
    if sum(ref_sizes) != int(image_latents.shape[1]):
        raise RuntimeError(
            f"Qwen ref grid token sum {sum(ref_sizes)} != image_latents.shape[1] {image_latents.shape[1]}"
        )

    return {
        "pipe": pipe,
        "model": model,
        "dev": dev,
        "req_t0": req_t0,
        "height": int(height),
        "width": int(width),
        "vae_image_sizes": vae_image_sizes,
        "ref_grids": ref_grids,
        "ref_sizes": ref_sizes,
        "full_img_shapes": full_img_shapes,
        "do_true_cfg": do_true_cfg,
        "prompt_embeds": prompt_embeds,
        "prompt_embeds_mask": prompt_embeds_mask,
        "negative_prompt_embeds": negative_prompt_embeds,
        "negative_prompt_embeds_mask": negative_prompt_embeds_mask,
        "latents": latents,
        "image_latents": image_latents,
        "timesteps": timesteps,
        "n_steps": int(n_steps),
        "preprocess_s": preprocess_s,
        "encode_prompt_s": encode_prompt_s,
        "vae_encode_s": vae_encode_s,
        "frontend_s": frontend_s,
    }


@torch.no_grad()
def calibrate_qwen_topi_anchors(
    rt: Any,
    cases: Sequence[dict[str, Any]],
    *,
    num_anchor_layers: int = 6,
    resolution_mode: str = "native",
    seed: int = 0,
    steps: int | None = None,
    probe_step: int = 0,
    q_chunk: int = 256,
) -> dict[str, Any]:
    """Stage-1 offline ToPi calibration on ``Cal12`` cases for Qwen-Image-Edit-2509."""
    if not cases:
        raise ValueError("calibrate_qwen_topi_anchors requires at least one calibration case")
    num_layers = len(rt.model.transformer_blocks)
    sens_sum = [0.0 for _ in range(num_layers)]
    case_keys: list[str] = []

    for c_idx, case in enumerate(cases):
        case_keys.append(str(case.get("key", c_idx)))
        imgs, _, _, _, _ = resolve_case_images_for_mode(case, resolution_mode=resolution_mode, multiple_of=32)
        need_neg_prompt = int(probe_step) > 0 and float(getattr(rt, "cfg", 4.0)) > 1.0
        prep = _prepare_qwen_inputs(
            rt,
            images=imgs,
            prompt=str(case["prompt"]),
            negative_prompt="" if need_neg_prompt else None,
            seed=int(seed),
            resolution_mode=resolution_mode,
            steps=steps,
        )
        pipe = prep["pipe"]
        model = prep["model"]
        latents = prep["latents"]
        image_latents = prep["image_latents"]
        timesteps = prep["timesteps"]
        n_steps = prep["n_steps"]
        p_step = max(0, min(n_steps - 1, int(probe_step)))
        n_noisy = int(latents.shape[1])
        n_ref = int(image_latents.shape[1])

        for step_i, t in enumerate(timesteps):
            model_inp = torch.cat([latents, image_latents], dim=1)
            ts_arg = t.expand(latents.shape[0]).to(latents.dtype)
            if step_i == p_step:
                with install_qwen_topi_probe(
                    model,
                    n_noisy=n_noisy,
                    n_ref=n_ref,
                    target_layers=None,
                    compute_token_scores=False,
                    q_chunk=q_chunk,
                    active=True,
                ) as probe:
                    model(
                        hidden_states=model_inp,
                        timestep=ts_arg / 1000.0,
                        guidance=None,
                        encoder_hidden_states=prep["prompt_embeds"],
                        encoder_hidden_states_mask=prep["prompt_embeds_mask"],
                        img_shapes=prep["full_img_shapes"],
                        return_dict=False,
                    )
                for l_idx in range(num_layers):
                    sens_sum[l_idx] += float(probe["layer_sensitivity"].get(l_idx, 0.0))
                break

            noise_pred = model(
                hidden_states=model_inp,
                timestep=ts_arg / 1000.0,
                guidance=None,
                encoder_hidden_states=prep["prompt_embeds"],
                encoder_hidden_states_mask=prep["prompt_embeds_mask"],
                img_shapes=prep["full_img_shapes"],
                return_dict=False,
            )[0][:, :n_noisy]
            if prep["do_true_cfg"]:
                neg_pred = model(
                    hidden_states=model_inp,
                    timestep=ts_arg / 1000.0,
                    guidance=None,
                    encoder_hidden_states=prep["negative_prompt_embeds"],
                    encoder_hidden_states_mask=prep["negative_prompt_embeds_mask"],
                    img_shapes=prep["full_img_shapes"],
                    return_dict=False,
                )[0][:, :n_noisy]
                comb = neg_pred + float(rt.cfg) * (noise_pred - neg_pred)
                c_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                n_norm = torch.norm(comb, dim=-1, keepdim=True).clamp_min(1e-8)
                noise_pred = comb * (c_norm / n_norm)
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    mean_sens = [val / float(len(cases)) for val in sens_sum]
    k = max(1, min(num_layers, int(num_anchor_layers)))
    ranked = sorted(range(num_layers), key=lambda idx: (-mean_sens[idx], idx))[:k]
    return {
        "model": "qwen",
        "num_cases": len(cases),
        "resolution_mode": str(resolution_mode),
        "probe_step": int(probe_step),
        "num_layers": num_layers,
        "num_anchor_layers": int(num_anchor_layers),
        "anchor_layers": sorted(ranked),
        "layer_sensitivity": mean_sens,
        "per_case_keys": case_keys,
    }


@torch.no_grad()
def run_qwen_topi(
    rt: Any,
    *,
    images: list[Image.Image],
    image_hashes: list[str] | None = None,
    prompt: str,
    seed: int = 0,
    cfg_spec: ToPiConfig,
    resolution_mode: str = "native",
    negative_prompt: str = "",
    steps: int | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run ToPi (or matched-budget Uniform-Downsample control) with physical slicing on Qwen-Image-Edit."""
    del image_hashes
    dev = rt.pipe._execution_device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    prep = _prepare_qwen_inputs(
        rt,
        images=images,
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        resolution_mode=resolution_mode,
        steps=steps,
    )
    pipe = prep["pipe"]
    model = prep["model"]
    latents = prep["latents"]
    image_latents = prep["image_latents"]
    timesteps = prep["timesteps"]
    n_steps = prep["n_steps"]
    n_noisy = int(latents.shape[1])
    ref_sizes: list[int] = prep["ref_sizes"]
    ref_grids: list[tuple[int, int]] = prep["ref_grids"]
    total_ref = sum(ref_sizes)
    num_layers = len(model.transformer_blocks)
    anchor_layers = _resolve_anchor_layers(cfg_spec.anchor_layers, num_layers, cfg_spec.num_anchor_layers)

    if cfg_spec.score_mode == "uniform_downsample":
        effective_prune_start = int(cfg_spec.prune_start_step)
        probe_step = -1
        keep_indices = select_uniform_downsample_indices(ref_grids, cfg_spec.keep_ratio)
    else:
        effective_prune_start = max(1, int(cfg_spec.prune_start_step)) if total_ref > 0 else n_steps
        probe_step = max(0, min(n_steps - 1, effective_prune_start - 1))
        keep_indices = None

    keep_idx_dev: torch.Tensor | None = keep_indices.to(device=dev) if keep_indices is not None else None
    probe_score_s = 0.0
    did_probe = False
    full_steps_n = 0
    pruned_steps_n = 0
    full_calls_n = 0
    pruned_calls_n = 0
    min_img_seq_seen = n_noisy + total_ref
    max_img_seq_seen = 0
    probed_layers_ok = cfg_spec.score_mode == "uniform_downsample"
    scores_valid = cfg_spec.score_mode == "uniform_downsample"

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_den0 = time.perf_counter()

    for step_i, t in enumerate(timesteps):
        use_pruned = step_i >= effective_prune_start and total_ref > 0 and keep_idx_dev is not None
        cur_img_len = n_noisy + (int(keep_idx_dev.numel()) if use_pruned and keep_idx_dev is not None else total_ref)
        min_img_seq_seen = min(min_img_seq_seen, cur_img_len)
        max_img_seq_seen = max(max_img_seq_seen, cur_img_len)
        if use_pruned:
            pruned_steps_n += 1
        else:
            full_steps_n += 1

        ts_arg = t.expand(latents.shape[0]).to(latents.dtype)

        if step_i == probe_step and keep_idx_dev is None and total_ref > 0:
            did_probe = True
            t_p0 = time.perf_counter()
            model_inp = torch.cat([latents, image_latents], dim=1)
            with install_qwen_topi_probe(
                model,
                n_noisy=n_noisy,
                n_ref=total_ref,
                target_layers=anchor_layers,
                compute_token_scores=True,
                q_chunk=cfg_spec.attn_probe_q_chunk,
                active=True,
            ) as probe:
                noise_pred = model(
                    hidden_states=model_inp,
                    timestep=ts_arg / 1000.0,
                    guidance=None,
                    encoder_hidden_states=prep["prompt_embeds"],
                    encoder_hidden_states_mask=prep["prompt_embeds_mask"],
                    img_shapes=prep["full_img_shapes"],
                    return_dict=False,
                )[0][:, :n_noisy]
            full_calls_n += 1
            tok_scores = probe["token_scores"]
            probed_layers_ok = len(probe["layer_sensitivity"]) == len(anchor_layers)
            if tok_scores is None or int(tok_scores.numel()) != total_ref:
                raise RuntimeError(f"Qwen ToPi probe produced invalid token_scores: {tok_scores}")
            scores_valid = bool(torch.isfinite(tok_scores).all().item())
            keep_indices = select_topi_keep_indices(
                tok_scores.cpu(),
                cfg_spec.keep_ratio,
                ref_sizes,
                min_keep_per_ref_frac=cfg_spec.min_keep_per_ref_frac,
            )
            keep_idx_dev = keep_indices.to(device=dev)
            probe_score_s = time.perf_counter() - t_p0
        else:
            noise_pred = run_qwen_topi_step_wrapper(
                model,
                noisy_latents=latents,
                image_latents=image_latents,
                keep_indices=keep_idx_dev if use_pruned else None,
                full_img_shapes=prep["full_img_shapes"],
                encoder_hidden_states=prep["prompt_embeds"],
                encoder_hidden_states_mask=prep["prompt_embeds_mask"],
                timestep=ts_arg / 1000.0,
                guidance=None,
            )
            if use_pruned:
                pruned_calls_n += 1
            else:
                full_calls_n += 1

        if prep["do_true_cfg"]:
            neg_pred = run_qwen_topi_step_wrapper(
                model,
                noisy_latents=latents,
                image_latents=image_latents,
                keep_indices=keep_idx_dev if use_pruned else None,
                full_img_shapes=prep["full_img_shapes"],
                encoder_hidden_states=prep["negative_prompt_embeds"],
                encoder_hidden_states_mask=prep["negative_prompt_embeds_mask"],
                timestep=ts_arg / 1000.0,
                guidance=None,
            )
            if use_pruned:
                pruned_calls_n += 1
            else:
                full_calls_n += 1
            comb = neg_pred + float(rt.cfg) * (noise_pred - neg_pred)
            c_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
            n_norm = torch.norm(comb, dim=-1, keepdim=True).clamp_min(1e-8)
            noise_pred = comb * (c_norm / n_norm)

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    denoise_s = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    unpacked = pipe._unpack_latents(latents, prep["height"], prep["width"], pipe.vae_scale_factor).to(pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(unpacked.device, unpacked.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
        unpacked.device, unpacked.dtype
    )
    unpacked = unpacked / latents_std + latents_mean
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0][:, :, 0]
    out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    vae_decode_s = time.perf_counter() - t_dec0
    total_s = time.perf_counter() - prep["req_t0"]

    if keep_indices is None:
        keep_indices = torch.arange(total_ref, dtype=torch.long)
    keep_cpu = keep_indices.detach().cpu()
    kept_ref = int(keep_cpu.numel())
    per_ref_kept = _compute_per_ref_kept_counts(keep_cpu, ref_sizes)

    n_txt_pos = int(prep["prompt_embeds"].shape[1])
    full_step_macs = int(per_ref_qwen_call_macs(model, [n_noisy, total_ref], [0], n_txt_pos)["total"])
    pruned_step_macs = int(per_ref_qwen_call_macs(model, [n_noisy, kept_ref], [0], n_txt_pos)["total"])
    if prep["do_true_cfg"]:
        n_txt_neg = int(prep["negative_prompt_embeds"].shape[1])
        full_step_macs += int(per_ref_qwen_call_macs(model, [n_noisy, total_ref], [0], n_txt_neg)["total"])
        pruned_step_macs += int(per_ref_qwen_call_macs(model, [n_noisy, kept_ref], [0], n_txt_neg)["total"])

    qwen_heads = int(getattr(model.config, "num_attention_heads", 24))
    qwen_head_dim = int(getattr(model.config, "attention_head_dim", 128))
    qwen_inner_dim = int(getattr(model, "inner_dim", qwen_heads * qwen_head_dim))
    if did_probe and cfg_spec.score_mode == "topi_attn_vnorm":
        probe_overhead_macs = int(
            len(anchor_layers) * 2 * n_noisy * (n_txt_pos + n_noisy + total_ref) * qwen_inner_dim
        )
    else:
        probe_overhead_macs = 0

    theoretical_native_macs = int(n_steps * full_step_macs)
    theoretical_method_macs = int(
        full_steps_n * full_step_macs + pruned_steps_n * pruned_step_macs + probe_overhead_macs
    )
    mac_speedup = float(theoretical_native_macs) / float(max(1, theoretical_method_macs))

    noisy_h = int(prep["height"]) // int(pipe.vae_scale_factor) // 2
    noisy_w = int(prep["width"]) // int(pipe.vae_scale_factor) // 2
    mechanism_valid = bool(
        probed_layers_ok
        and scores_valid
        and sum(per_ref_kept) == kept_ref
        and (pruned_steps_n == 0 or min_img_seq_seen == n_noisy + kept_ref)
    )

    gc.collect()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return out_img, {
        "arm": "Uniform-Downsample" if cfg_spec.score_mode == "uniform_downsample" else "ToPi",
        "theoretical_native_macs": theoretical_native_macs,
        "theoretical_method_macs": theoretical_method_macs,
        "theoretical_macs_speedup": mac_speedup,
        "topi_stats": {
            "score_mode": str(cfg_spec.score_mode),
            "anchor_layers": list(anchor_layers),
            "total_ref_tokens": int(total_ref),
            "kept_ref_tokens": int(kept_ref),
            "actual_keep_ratio": float(kept_ref / max(1, total_ref)) if total_ref > 0 else 1.0,
            "per_ref_kept_counts": per_ref_kept,
            "prune_start_step": int(effective_prune_start),
            "probe_overhead_macs": int(probe_overhead_macs),
            "mechanism_valid": mechanism_valid,
            "config": cfg_spec.to_dict(),
        },
        "action_audit": {
            "n_full_steps": int(full_steps_n),
            "n_pruned_steps": int(pruned_steps_n),
            "n_full_calls": int(full_calls_n),
            "n_pruned_calls": int(pruned_calls_n),
            "probe_step": int(probe_step) if probe_step >= 0 else None,
            "effective_prune_start_step": int(effective_prune_start),
            "expected_sliced_seq_len": int(n_noisy + kept_ref),
            "observed_min_img_seq_len": int(min_img_seq_seen),
            "observed_max_img_seq_len": int(max_img_seq_seen),
        },
        "timings": {
            "preprocess_s": prep["preprocess_s"],
            "encode_prompt_s": prep["encode_prompt_s"],
            "vae_encode_s": prep["vae_encode_s"],
            "frontend_s": prep["frontend_s"],
            "probe_score_s": probe_score_s,
            "denoise_s": denoise_s,
            "vae_decode_s": vae_decode_s,
            "total_request_s": total_s,
        },
        "geometry": {
            "resolution_mode": str(resolution_mode),
            "target_hw": [int(prep["height"]), int(prep["width"])],
            "vae_image_sizes": [list(sz) for sz in prep["vae_image_sizes"]],
            "ref_latent_grids": [[int(gh), int(gw)] for gh, gw in ref_grids],
            "noisy_latent_grid": [int(noisy_h), int(noisy_w)],
        },
        "peak_vram_mib": peak_vram_mib,
    }
