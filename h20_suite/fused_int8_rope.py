# SPDX-License-Identifier: Apache-2.0
"""Pre-RoPE Grouped-INT8 codec, Triton fused dequant+RoPE+scatter kernels, LastReaderSlotPool, and BoundedPinnedRingBuffer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

LayoutType = Literal["flux2", "qwen"]

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU hosts without Triton
    triton = None
    tl = None


def triton_available() -> bool:
    return triton is not None


def _is_power_of_two(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


def _validate_layout_and_dims(
    shape: tuple[int, ...],
    layout: LayoutType,
    group_size: int | None = 32,
    *,
    require_power_of_two: bool = False,
) -> tuple[int, int, int, int]:
    if len(shape) != 4:
        raise ValueError(f"Expected 4D tensor, got shape={shape}")
    if layout == "flux2":
        batch, heads, seq_len, head_dim = shape
    elif layout == "qwen":
        batch, seq_len, heads, head_dim = shape
    else:
        raise ValueError(f"Unknown layout={layout!r}; expected 'flux2' or 'qwen'")
    if min(batch, heads, seq_len, head_dim) < 1:
        raise ValueError(f"Non-empty dimensions required, got shape={shape}")
    if group_size is not None:
        if group_size not in (32, 64):
            raise ValueError(f"group_size must be 32 or 64, got {group_size}")
        if head_dim % group_size != 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} must be even and divisible by group_size={group_size}")
        num_groups = head_dim // group_size
        if require_power_of_two and not _is_power_of_two(num_groups):
            raise ValueError(f"num_groups={num_groups} must be a power of 2 for Triton tl.arange")
    elif head_dim % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be even")
    if require_power_of_two and not _is_power_of_two(head_dim):
        raise ValueError(f"head_dim={head_dim} must be a power of 2 for Triton tl.arange")
    return batch, heads, seq_len, head_dim


def _validate_scatter_indices(
    *,
    src_seq: int,
    dst_seq: int,
    head_dim: int,
    dst_offset: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    active_indices: torch.Tensor | None,
    rope_indices: torch.Tensor | None,
    device: torch.device,
) -> int:
    if active_indices is not None:
        if active_indices.ndim != 1 or active_indices.dtype != torch.int32:
            raise ValueError(
                f"active_indices must be 1D int32, got shape={tuple(active_indices.shape)} dtype={active_indices.dtype}"
            )
        if not active_indices.is_contiguous():
            raise ValueError("active_indices must be contiguous")
        if active_indices.device != device:
            raise ValueError(f"active_indices device {active_indices.device} != output device {device}")
        m_tokens = int(active_indices.numel())
    else:
        m_tokens = src_seq

    if m_tokens == 0:
        return 0
    if dst_offset < 0 or dst_offset + m_tokens > dst_seq:
        raise ValueError(f"dst range [{dst_offset}, {dst_offset + m_tokens}) exceeds dst_seq={dst_seq}")
    if cos.ndim != 2 or sin.ndim != 2 or tuple(cos.shape) != tuple(sin.shape) or cos.shape[1] != head_dim:
        raise ValueError(f"cos/sin must be [S_rope, {head_dim}], got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if rope_indices is not None:
        if rope_indices.ndim != 1 or rope_indices.dtype != torch.int32 or int(rope_indices.numel()) != m_tokens:
            raise ValueError(
                f"rope_indices must be 1D int32 of length {m_tokens}, got {tuple(rope_indices.shape)} {rope_indices.dtype}"
            )
        if not rope_indices.is_contiguous():
            raise ValueError("rope_indices must be contiguous")
        if rope_indices.device != device:
            raise ValueError(f"rope_indices device {rope_indices.device} != output device {device}")
    return m_tokens


def quantize_grouped_int8(
    tensor: torch.Tensor,
    *,
    group_size: int = 32,
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT8 quantization along the last dimension."""
    if scale_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"scale_dtype must be float16 or bfloat16, got {scale_dtype}")
    head_dim = tensor.shape[-1]
    if head_dim % group_size != 0:
        raise ValueError(f"Last dim {head_dim} not divisible by group_size={group_size}")
    num_groups = head_dim // group_size
    grouped = tensor.detach().float().reshape(*tensor.shape[:-1], num_groups, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8)
    scale = (amax / 127.0).to(scale_dtype)
    q = torch.round(grouped / scale.float()).clamp(-128.0, 127.0).to(torch.int8)
    return q.reshape(tensor.shape).contiguous(), scale.squeeze(-1).contiguous()


def dequantize_grouped_int8(
    q: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Reference PyTorch grouped-INT8 dequantization."""
    head_dim = q.shape[-1]
    num_groups = scale.shape[-1]
    group_size = head_dim // num_groups
    out = q.float().reshape(*q.shape[:-1], num_groups, group_size) * scale.float().unsqueeze(-1)
    return out.reshape(q.shape).to(out_dtype)


@dataclass
class PreRopeInt8KV:
    """Pre-RoPE grouped-INT8 compressed K and raw V for one reference segment."""

    k_int8: torch.Tensor
    k_scale: torch.Tensor
    v_int8: torch.Tensor
    v_scale: torch.Tensor
    layout: LayoutType
    group_size: int
    scale_dtype: torch.dtype
    shape: tuple[int, int, int, int]

    @property
    def batch_size(self) -> int:
        return self.shape[0]

    @property
    def num_heads(self) -> int:
        return self.shape[1] if self.layout == "flux2" else self.shape[2]

    @property
    def seq_len(self) -> int:
        return self.shape[2] if self.layout == "flux2" else self.shape[1]

    @property
    def head_dim(self) -> int:
        return self.shape[3]

    @property
    def bf16_bytes(self) -> int:
        numel = 1
        for dim in self.shape:
            numel *= dim
        return 2 * numel * 2

    @property
    def compressed_bytes(self) -> int:
        return (
            self.k_int8.numel() * self.k_int8.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_int8.numel() * self.v_int8.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return float(self.bf16_bytes) / float(self.compressed_bytes)

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> PreRopeInt8KV:
        return PreRopeInt8KV(
            k_int8=self.k_int8.to(device, non_blocking=non_blocking),
            k_scale=self.k_scale.to(device, non_blocking=non_blocking),
            v_int8=self.v_int8.to(device, non_blocking=non_blocking),
            v_scale=self.v_scale.to(device, non_blocking=non_blocking),
            layout=self.layout,
            group_size=self.group_size,
            scale_dtype=self.scale_dtype,
            shape=self.shape,
        )

    def pin_memory(self) -> PreRopeInt8KV:
        return PreRopeInt8KV(
            k_int8=self.k_int8.pin_memory(),
            k_scale=self.k_scale.pin_memory(),
            v_int8=self.v_int8.pin_memory(),
            v_scale=self.v_scale.pin_memory(),
            layout=self.layout,
            group_size=self.group_size,
            scale_dtype=self.scale_dtype,
            shape=self.shape,
        )


def copy_tensor_to_host_async(
    src: torch.Tensor,
    *,
    copy_stream: Any = None,
    pin_memory: bool = True,
) -> torch.Tensor:
    """Copy a tensor to CPU (pinned when CUDA is available) cleanly overlapping on ``copy_stream``."""
    t_src = src.detach()
    if not t_src.is_contiguous():
        t_src = t_src.contiguous()
    if t_src.device.type != "cuda":
        return t_src.clone()
    use_pin = bool(pin_memory and torch.cuda.is_available())
    dst = torch.empty(tuple(t_src.shape), dtype=t_src.dtype, device="cpu", pin_memory=use_pin)
    if copy_stream is not None:
        cur = torch.cuda.current_stream(t_src.device)
        ev = torch.cuda.Event()
        ev.record(cur)
        t_src.record_stream(copy_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev)
            dst.copy_(t_src, non_blocking=True)
    else:
        dst.copy_(t_src, non_blocking=False)
    return dst


def copy_int8_kv_to_host_async(
    packed: PreRopeInt8KV,
    *,
    copy_stream: Any = None,
    pin_memory: bool = True,
) -> PreRopeInt8KV:
    """Transfer a GPU ``PreRopeInt8KV`` packet to pinned host RAM over a shared ``copy_stream`` event."""
    if packed.k_int8.device.type != "cuda":
        return packed.pin_memory() if (pin_memory and torch.cuda.is_available()) else packed
    use_pin = bool(pin_memory and torch.cuda.is_available())
    dev = packed.k_int8.device
    k_i8 = packed.k_int8.detach().contiguous()
    k_sc = packed.k_scale.detach().contiguous()
    v_i8 = packed.v_int8.detach().contiguous()
    v_sc = packed.v_scale.detach().contiguous()

    k_i8_cpu = torch.empty(tuple(k_i8.shape), dtype=k_i8.dtype, device="cpu", pin_memory=use_pin)
    k_sc_cpu = torch.empty(tuple(k_sc.shape), dtype=k_sc.dtype, device="cpu", pin_memory=use_pin)
    v_i8_cpu = torch.empty(tuple(v_i8.shape), dtype=v_i8.dtype, device="cpu", pin_memory=use_pin)
    v_sc_cpu = torch.empty(tuple(v_sc.shape), dtype=v_sc.dtype, device="cpu", pin_memory=use_pin)

    if copy_stream is not None:
        cur = torch.cuda.current_stream(dev)
        ev = torch.cuda.Event()
        ev.record(cur)
        k_i8.record_stream(copy_stream)
        k_sc.record_stream(copy_stream)
        v_i8.record_stream(copy_stream)
        v_sc.record_stream(copy_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev)
            k_i8_cpu.copy_(k_i8, non_blocking=True)
            k_sc_cpu.copy_(k_sc, non_blocking=True)
            v_i8_cpu.copy_(v_i8, non_blocking=True)
            v_sc_cpu.copy_(v_sc, non_blocking=True)
    else:
        k_i8_cpu.copy_(k_i8, non_blocking=False)
        k_sc_cpu.copy_(k_sc, non_blocking=False)
        v_i8_cpu.copy_(v_i8, non_blocking=False)
        v_sc_cpu.copy_(v_sc, non_blocking=False)

    return PreRopeInt8KV(
        k_int8=k_i8_cpu,
        k_scale=k_sc_cpu,
        v_int8=v_i8_cpu,
        v_scale=v_sc_cpu,
        layout=packed.layout,
        group_size=packed.group_size,
        scale_dtype=packed.scale_dtype,
        shape=packed.shape,
    )


def encode_pre_rope_grouped_int8(
    k_pre_rope: torch.Tensor,
    v_raw: torch.Tensor,
    *,
    layout: LayoutType,
    group_size: int = 32,
    scale_dtype: torch.dtype = torch.float16,
) -> PreRopeInt8KV:
    """Encode Pre-RoPE K and raw V into grouped-INT8 payload + FP16/BF16 scales."""
    if tuple(k_pre_rope.shape) != tuple(v_raw.shape):
        raise ValueError(f"K shape {tuple(k_pre_rope.shape)} != V shape {tuple(v_raw.shape)}")
    shape = tuple(int(d) for d in k_pre_rope.shape)
    _validate_layout_and_dims(shape, layout, group_size)
    k_int8, k_scale = quantize_grouped_int8(k_pre_rope, group_size=group_size, scale_dtype=scale_dtype)
    v_int8, v_scale = quantize_grouped_int8(v_raw, group_size=group_size, scale_dtype=scale_dtype)
    return PreRopeInt8KV(
        k_int8=k_int8,
        k_scale=k_scale,
        v_int8=v_int8,
        v_scale=v_scale,
        layout=layout,
        group_size=group_size,
        scale_dtype=scale_dtype,
        shape=shape,  # type: ignore[arg-type]
    )


def freqs_cis_to_cos_sin(freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Qwen complex freqs_cis [S, D//2] into real float32 (cos, sin) [S, D]."""
    if not torch.is_complex(freqs_cis):
        raise ValueError(f"Expected complex freqs_cis tensor, got dtype={freqs_cis.dtype}")
    if freqs_cis.ndim != 2:
        raise ValueError(f"Expected 2D freqs_cis [S, D//2], got shape={tuple(freqs_cis.shape)}")
    cos = freqs_cis.real.to(torch.float32).repeat_interleave(2, dim=-1).contiguous()
    sin = freqs_cis.imag.to(torch.float32).repeat_interleave(2, dim=-1).contiguous()
    return cos, sin


def apply_rope_pytorch_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layout: LayoutType,
) -> torch.Tensor:
    """Exact non-quantized PyTorch RoPE matching diffusers Flux2 and QwenImage."""
    if cos.ndim != 2 or sin.ndim != 2 or tuple(cos.shape) != tuple(sin.shape):
        raise ValueError(f"cos/sin must have matching 2D shapes [S, D], got {tuple(cos.shape)} and {tuple(sin.shape)}")
    seq_dim = 2 if layout == "flux2" else 1
    if x.shape[seq_dim] != cos.shape[0] or x.shape[-1] != cos.shape[1]:
        raise ValueError(f"RoPE table shape {tuple(cos.shape)} incompatible with x shape {tuple(x.shape)} ({layout})")
    if layout == "flux2":
        c = cos[None, None, :, :].to(device=x.device, dtype=torch.float32)
        s = sin[None, None, :, :].to(device=x.device, dtype=torch.float32)
    elif layout == "qwen":
        c = cos[None, :, None, :].to(device=x.device, dtype=torch.float32)
        s = sin[None, :, None, :].to(device=x.device, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown layout={layout!r}")

    xf = x.float()
    x_real, x_imag = xf.reshape(*xf.shape[:-1], -1, 2).unbind(-1)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
    return (xf * c + x_rot * s).to(x.dtype)


if triton is not None:

    @triton.jit
    def _fused_int8_rope_kv_scatter_kernel(
        k_int8_ptr,
        k_scale_ptr,
        v_int8_ptr,
        v_scale_ptr,
        cos_ptr,
        sin_ptr,
        active_indices_ptr,
        rope_indices_ptr,
        k_out_ptr,
        v_out_ptr,
        M: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        dst_offset,
        rope_offset,
        src_stride_b,
        src_stride_s,
        src_stride_h,
        scale_stride_b,
        scale_stride_s,
        scale_stride_h,
        out_stride_b,
        out_stride_s,
        out_stride_h,
        cos_stride_s,
        HAS_ACTIVE_IDX: tl.constexpr,
        HAS_ROPE_IDX: tl.constexpr,
        ROPE_USE_ACTIVE_IDX: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m < M
        m_i64 = m.to(tl.int64)
        d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)
        g_offs = tl.arange(0, NUM_GROUPS).to(tl.int64)
        dst_off_i64 = tl.cast(dst_offset, tl.int64)
        rope_off_i64 = tl.cast(rope_offset, tl.int64)

        if HAS_ACTIVE_IDX:
            src_idx = tl.load(active_indices_ptr + m_i64, mask=m_mask, other=0).to(tl.int64)
        else:
            src_idx = m_i64

        if HAS_ROPE_IDX:
            rope_idx = tl.load(rope_indices_ptr + m_i64, mask=m_mask, other=0).to(tl.int64)
        elif ROPE_USE_ACTIVE_IDX:
            rope_idx = rope_off_i64 + src_idx
        else:
            rope_idx = rope_off_i64 + m_i64

        src_base = (
            b * tl.cast(src_stride_b, tl.int64)
            + h * tl.cast(src_stride_h, tl.int64)
            + src_idx[:, None] * tl.cast(src_stride_s, tl.int64)
            + d_offs[None, :]
        )
        scale_base = (
            b * tl.cast(scale_stride_b, tl.int64)
            + h * tl.cast(scale_stride_h, tl.int64)
            + src_idx[:, None] * tl.cast(scale_stride_s, tl.int64)
            + g_offs[None, :]
        )

        k_q = tl.load(k_int8_ptr + src_base, mask=m_mask[:, None], other=0).to(tl.float32)
        v_q = tl.load(v_int8_ptr + src_base, mask=m_mask[:, None], other=0).to(tl.float32)

        k_s_grp = tl.load(k_scale_ptr + scale_base, mask=m_mask[:, None], other=1.0).to(tl.float32)
        v_s_grp = tl.load(v_scale_ptr + scale_base, mask=m_mask[:, None], other=1.0).to(tl.float32)

        k_s = tl.reshape(tl.broadcast_to(k_s_grp[:, :, None], (BLOCK_M, NUM_GROUPS, GROUP_SIZE)), (BLOCK_M, HEAD_DIM))
        v_s = tl.reshape(tl.broadcast_to(v_s_grp[:, :, None], (BLOCK_M, NUM_GROUPS, GROUP_SIZE)), (BLOCK_M, HEAD_DIM))

        k_deq = k_q * k_s
        v_deq = v_q * v_s

        cos_s_i64 = tl.cast(cos_stride_s, tl.int64)
        cos_vec = tl.load(cos_ptr + rope_idx[:, None] * cos_s_i64 + d_offs[None, :], mask=m_mask[:, None], other=1.0).to(
            tl.float32
        )
        sin_vec = tl.load(sin_ptr + rope_idx[:, None] * cos_s_i64 + d_offs[None, :], mask=m_mask[:, None], other=0.0).to(
            tl.float32
        )

        k_even, k_odd = tl.split(tl.reshape(k_deq, (BLOCK_M, HEAD_DIM // 2, 2)))
        k_rot = tl.interleave(-k_odd, k_even)
        k_out_val = k_deq * cos_vec + k_rot * sin_vec

        dst_tok = dst_off_i64 + m_i64
        dst_base = (
            b * tl.cast(out_stride_b, tl.int64)
            + h * tl.cast(out_stride_h, tl.int64)
            + dst_tok[:, None] * tl.cast(out_stride_s, tl.int64)
            + d_offs[None, :]
        )

        if OUT_IS_BF16:
            tl.store(k_out_ptr + dst_base, k_out_val.to(tl.bfloat16), mask=m_mask[:, None])
            tl.store(v_out_ptr + dst_base, v_deq.to(tl.bfloat16), mask=m_mask[:, None])
        else:
            tl.store(k_out_ptr + dst_base, k_out_val, mask=m_mask[:, None])
            tl.store(v_out_ptr + dst_base, v_deq, mask=m_mask[:, None])

    @triton.jit
    def _fused_bf16_rope_kv_scatter_kernel(
        k_in_ptr,
        v_in_ptr,
        cos_ptr,
        sin_ptr,
        active_indices_ptr,
        rope_indices_ptr,
        k_out_ptr,
        v_out_ptr,
        M: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        dst_offset,
        rope_offset,
        src_stride_b,
        src_stride_s,
        src_stride_h,
        out_stride_b,
        out_stride_s,
        out_stride_h,
        cos_stride_s,
        HAS_ACTIVE_IDX: tl.constexpr,
        HAS_ROPE_IDX: tl.constexpr,
        ROPE_USE_ACTIVE_IDX: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m < M
        m_i64 = m.to(tl.int64)
        d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)
        dst_off_i64 = tl.cast(dst_offset, tl.int64)
        rope_off_i64 = tl.cast(rope_offset, tl.int64)

        if HAS_ACTIVE_IDX:
            src_idx = tl.load(active_indices_ptr + m_i64, mask=m_mask, other=0).to(tl.int64)
        else:
            src_idx = m_i64

        if HAS_ROPE_IDX:
            rope_idx = tl.load(rope_indices_ptr + m_i64, mask=m_mask, other=0).to(tl.int64)
        elif ROPE_USE_ACTIVE_IDX:
            rope_idx = rope_off_i64 + src_idx
        else:
            rope_idx = rope_off_i64 + m_i64

        src_base = (
            b * tl.cast(src_stride_b, tl.int64)
            + h * tl.cast(src_stride_h, tl.int64)
            + src_idx[:, None] * tl.cast(src_stride_s, tl.int64)
            + d_offs[None, :]
        )
        k_val = tl.load(k_in_ptr + src_base, mask=m_mask[:, None], other=0.0).to(tl.float32)
        v_val = tl.load(v_in_ptr + src_base, mask=m_mask[:, None], other=0.0)

        cos_s_i64 = tl.cast(cos_stride_s, tl.int64)
        cos_vec = tl.load(cos_ptr + rope_idx[:, None] * cos_s_i64 + d_offs[None, :], mask=m_mask[:, None], other=1.0).to(
            tl.float32
        )
        sin_vec = tl.load(sin_ptr + rope_idx[:, None] * cos_s_i64 + d_offs[None, :], mask=m_mask[:, None], other=0.0).to(
            tl.float32
        )

        k_even, k_odd = tl.split(tl.reshape(k_val, (BLOCK_M, HEAD_DIM // 2, 2)))
        k_rot = tl.interleave(-k_odd, k_even)
        k_out_val = k_val * cos_vec + k_rot * sin_vec

        dst_tok = dst_off_i64 + m_i64
        dst_base = (
            b * tl.cast(out_stride_b, tl.int64)
            + h * tl.cast(out_stride_h, tl.int64)
            + dst_tok[:, None] * tl.cast(out_stride_s, tl.int64)
            + d_offs[None, :]
        )

        if OUT_IS_BF16:
            tl.store(k_out_ptr + dst_base, k_out_val.to(tl.bfloat16), mask=m_mask[:, None])
            tl.store(v_out_ptr + dst_base, v_val.to(tl.bfloat16), mask=m_mask[:, None])
        else:
            tl.store(k_out_ptr + dst_base, k_out_val, mask=m_mask[:, None])
            tl.store(v_out_ptr + dst_base, v_val.to(tl.float32), mask=m_mask[:, None])


def _gather_tokens(tensor: torch.Tensor, active_indices: torch.Tensor | None, seq_dim: int) -> torch.Tensor:
    if active_indices is None:
        return tensor
    return tensor.index_select(seq_dim, active_indices.long())


def _resolve_rope_indices(
    m_tokens: int,
    *,
    cos: torch.Tensor,
    active_indices: torch.Tensor | None,
    rope_indices: torch.Tensor | None,
    rope_offset: int,
    rope_use_active_indices: bool,
) -> torch.Tensor:
    if rope_indices is not None:
        return rope_indices.long()
    if rope_use_active_indices and active_indices is not None:
        return active_indices.long() + int(rope_offset)
    return torch.arange(m_tokens, device=cos.device, dtype=torch.long) + int(rope_offset)


def triton_int8_dequant_rope_k_and_v_scatter(
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_int8: torch.Tensor,
    v_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    layout: LayoutType,
    group_size: int = 32,
    dst_offset: int = 0,
    active_indices: torch.Tensor | None = None,
    rope_indices: torch.Tensor | None = None,
    rope_offset: int = 0,
    rope_use_active_indices: bool = False,
    use_triton: bool = True,
) -> None:
    """Fused single-kernel INT8 dequant + RoPE(K) + V scatter with zero staging allocation."""
    if tuple(k_int8.shape) != tuple(v_int8.shape):
        raise ValueError(f"k_int8 shape {tuple(k_int8.shape)} != v_int8 shape {tuple(v_int8.shape)}")
    if tuple(k_scale.shape) != tuple(v_scale.shape):
        raise ValueError(f"k_scale shape {tuple(k_scale.shape)} != v_scale shape {tuple(v_scale.shape)}")
    if tuple(k_out.shape) != tuple(v_out.shape):
        raise ValueError(f"k_out shape {tuple(k_out.shape)} != v_out shape {tuple(v_out.shape)}")
    if k_out.dtype != v_out.dtype or k_out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"k_out/v_out must both be bfloat16 or float32, got {k_out.dtype}, {v_out.dtype}")

    device = k_out.device
    will_run_triton = bool(use_triton and triton is not None and device.type == "cuda")
    batch, heads, src_seq, head_dim = _validate_layout_and_dims(
        tuple(k_int8.shape), layout, group_size, require_power_of_two=will_run_triton
    )
    out_batch, out_heads, dst_seq, out_dim = _validate_layout_and_dims(
        tuple(k_out.shape), layout, group_size, require_power_of_two=will_run_triton
    )
    if (out_batch, out_heads, out_dim) != (batch, heads, head_dim):
        raise ValueError(f"Source/output geometry mismatch: src={tuple(k_int8.shape)} vs out={tuple(k_out.shape)}")

    num_groups = head_dim // group_size
    if k_scale.shape[:-1] != k_int8.shape[:-1] or k_scale.shape[-1] != num_groups:
        raise ValueError(f"Invalid scale shape {tuple(k_scale.shape)} for payload {tuple(k_int8.shape)} group_size={group_size}")

    M = _validate_scatter_indices(
        src_seq=src_seq,
        dst_seq=dst_seq,
        head_dim=head_dim,
        dst_offset=dst_offset,
        cos=cos,
        sin=sin,
        active_indices=active_indices,
        rope_indices=rope_indices,
        device=device,
    )
    if M == 0:
        return

    if not will_run_triton:
        seq_dim = 2 if layout == "flux2" else 1
        kq_sel = _gather_tokens(k_int8, active_indices, seq_dim)
        ks_sel = _gather_tokens(k_scale, active_indices, seq_dim)
        vq_sel = _gather_tokens(v_int8, active_indices, seq_dim)
        vs_sel = _gather_tokens(v_scale, active_indices, seq_dim)

        k_deq = dequantize_grouped_int8(kq_sel, ks_sel, out_dtype=torch.float32)
        v_deq = dequantize_grouped_int8(vq_sel, vs_sel, out_dtype=k_out.dtype)

        r_idx = _resolve_rope_indices(
            M,
            cos=cos,
            active_indices=active_indices,
            rope_indices=rope_indices,
            rope_offset=rope_offset,
            rope_use_active_indices=rope_use_active_indices,
        )
        cos_sel = cos.index_select(0, r_idx)
        sin_sel = sin.index_select(0, r_idx)
        k_rot = apply_rope_pytorch_ref(k_deq, cos_sel, sin_sel, layout=layout).to(k_out.dtype)

        if layout == "flux2":
            k_out[:, :, dst_offset : dst_offset + M, :].copy_(k_rot)
            v_out[:, :, dst_offset : dst_offset + M, :].copy_(v_deq)
        else:
            k_out[:, dst_offset : dst_offset + M, :, :].copy_(k_rot)
            v_out[:, dst_offset : dst_offset + M, :, :].copy_(v_deq)
        return

    if not (
        k_int8.is_contiguous()
        and k_scale.is_contiguous()
        and v_int8.is_contiguous()
        and v_scale.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and k_out.is_contiguous()
        and v_out.is_contiguous()
    ):
        raise ValueError("Triton fused scatter requires contiguous tensors")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError(f"cos/sin must be float32 for Triton kernel, got {cos.dtype}, {sin.dtype}")
    if (
        k_int8.device != device
        or k_scale.device != device
        or v_int8.device != device
        or v_scale.device != device
        or cos.device != device
        or sin.device != device
    ):
        raise ValueError("All tensors must reside on the same CUDA device for Triton kernel")

    if layout == "flux2":
        src_stride_b, src_stride_h, src_stride_s, _ = k_int8.stride()
        scale_stride_b, scale_stride_h, scale_stride_s, _ = k_scale.stride()
        out_stride_b, out_stride_h, out_stride_s, _ = k_out.stride()
    else:
        src_stride_b, src_stride_s, src_stride_h, _ = k_int8.stride()
        scale_stride_b, scale_stride_s, scale_stride_h, _ = k_scale.stride()
        out_stride_b, out_stride_s, out_stride_h, _ = k_out.stride()

    block_m = 16
    grid = (triton.cdiv(M, block_m), batch * heads)
    _fused_int8_rope_kv_scatter_kernel[grid](
        k_int8,
        k_scale,
        v_int8,
        v_scale,
        cos,
        sin,
        active_indices if active_indices is not None else k_int8,
        rope_indices if rope_indices is not None else k_int8,
        k_out,
        v_out,
        M=M,
        H=heads,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        NUM_GROUPS=num_groups,
        dst_offset=int(dst_offset),
        rope_offset=int(rope_offset),
        src_stride_b=src_stride_b,
        src_stride_s=src_stride_s,
        src_stride_h=src_stride_h,
        scale_stride_b=scale_stride_b,
        scale_stride_s=scale_stride_s,
        scale_stride_h=scale_stride_h,
        out_stride_b=out_stride_b,
        out_stride_s=out_stride_s,
        out_stride_h=out_stride_h,
        cos_stride_s=cos.stride(0),
        HAS_ACTIVE_IDX=active_indices is not None,
        HAS_ROPE_IDX=rope_indices is not None,
        ROPE_USE_ACTIVE_IDX=rope_use_active_indices and (active_indices is not None),
        OUT_IS_BF16=(k_out.dtype == torch.bfloat16),
        BLOCK_M=block_m,
        num_warps=4,
    )


def triton_bf16_rope_k_and_v_scatter(
    k_pre: torch.Tensor,
    v_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    layout: LayoutType,
    dst_offset: int = 0,
    active_indices: torch.Tensor | None = None,
    rope_indices: torch.Tensor | None = None,
    rope_offset: int = 0,
    rope_use_active_indices: bool = False,
    use_triton: bool = True,
) -> None:
    """Fused single-kernel BF16/FP32 copy + in-register RoPE(K) + V scatter."""
    if tuple(k_pre.shape) != tuple(v_raw.shape):
        raise ValueError(f"k_pre shape {tuple(k_pre.shape)} != v_raw shape {tuple(v_raw.shape)}")
    if tuple(k_out.shape) != tuple(v_out.shape):
        raise ValueError(f"k_out shape {tuple(k_out.shape)} != v_out shape {tuple(v_out.shape)}")
    if k_pre.dtype != v_raw.dtype or k_pre.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"k_pre/v_raw must both be bfloat16 or float32, got {k_pre.dtype}, {v_raw.dtype}")
    if k_out.dtype != v_out.dtype or k_out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"k_out/v_out must both be bfloat16 or float32, got {k_out.dtype}, {v_out.dtype}")

    device = k_out.device
    will_run_triton = bool(use_triton and triton is not None and device.type == "cuda")
    batch, heads, src_seq, head_dim = _validate_layout_and_dims(
        tuple(k_pre.shape), layout, group_size=None, require_power_of_two=will_run_triton
    )
    out_batch, out_heads, dst_seq, out_dim = _validate_layout_and_dims(
        tuple(k_out.shape), layout, group_size=None, require_power_of_two=will_run_triton
    )
    if (out_batch, out_heads, out_dim) != (batch, heads, head_dim):
        raise ValueError(f"Source/output geometry mismatch: src={tuple(k_pre.shape)} vs out={tuple(k_out.shape)}")

    M = _validate_scatter_indices(
        src_seq=src_seq,
        dst_seq=dst_seq,
        head_dim=head_dim,
        dst_offset=dst_offset,
        cos=cos,
        sin=sin,
        active_indices=active_indices,
        rope_indices=rope_indices,
        device=device,
    )
    if M == 0:
        return

    if not will_run_triton:
        seq_dim = 2 if layout == "flux2" else 1
        k_sel = _gather_tokens(k_pre, active_indices, seq_dim)
        v_sel = _gather_tokens(v_raw, active_indices, seq_dim)
        r_idx = _resolve_rope_indices(
            M,
            cos=cos,
            active_indices=active_indices,
            rope_indices=rope_indices,
            rope_offset=rope_offset,
            rope_use_active_indices=rope_use_active_indices,
        )
        cos_sel = cos.index_select(0, r_idx)
        sin_sel = sin.index_select(0, r_idx)
        k_rot = apply_rope_pytorch_ref(k_sel.float(), cos_sel, sin_sel, layout=layout).to(k_out.dtype)
        v_cast = v_sel.to(v_out.dtype)
        if layout == "flux2":
            k_out[:, :, dst_offset : dst_offset + M, :].copy_(k_rot)
            v_out[:, :, dst_offset : dst_offset + M, :].copy_(v_cast)
        else:
            k_out[:, dst_offset : dst_offset + M, :, :].copy_(k_rot)
            v_out[:, dst_offset : dst_offset + M, :, :].copy_(v_cast)
        return

    if not (
        k_pre.is_contiguous()
        and v_raw.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and k_out.is_contiguous()
        and v_out.is_contiguous()
    ):
        raise ValueError("Triton fused BF16 scatter requires contiguous tensors")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError(f"cos/sin must be float32 for Triton kernel, got {cos.dtype}, {sin.dtype}")
    if k_pre.device != device or v_raw.device != device or cos.device != device or sin.device != device:
        raise ValueError("All tensors must reside on the same CUDA device for Triton kernel")

    if layout == "flux2":
        src_stride_b, src_stride_h, src_stride_s, _ = k_pre.stride()
        out_stride_b, out_stride_h, out_stride_s, _ = k_out.stride()
    else:
        src_stride_b, src_stride_s, src_stride_h, _ = k_pre.stride()
        out_stride_b, out_stride_s, out_stride_h, _ = k_out.stride()

    block_m = 16
    grid = (triton.cdiv(M, block_m), batch * heads)
    _fused_bf16_rope_kv_scatter_kernel[grid](
        k_pre,
        v_raw,
        cos,
        sin,
        active_indices if active_indices is not None else k_pre,
        rope_indices if rope_indices is not None else k_pre,
        k_out,
        v_out,
        M=M,
        H=heads,
        HEAD_DIM=head_dim,
        dst_offset=int(dst_offset),
        rope_offset=int(rope_offset),
        src_stride_b=src_stride_b,
        src_stride_s=src_stride_s,
        src_stride_h=src_stride_h,
        out_stride_b=out_stride_b,
        out_stride_s=out_stride_s,
        out_stride_h=out_stride_h,
        cos_stride_s=cos.stride(0),
        HAS_ACTIVE_IDX=active_indices is not None,
        HAS_ROPE_IDX=rope_indices is not None,
        ROPE_USE_ACTIVE_IDX=rope_use_active_indices and (active_indices is not None),
        OUT_IS_BF16=(k_out.dtype == torch.bfloat16),
        BLOCK_M=block_m,
        num_warps=4,
    )


@dataclass
class _SlotState:
    slot_id: int
    k_buf: torch.Tensor
    v_buf: torch.Tensor
    ref_count: int = 0
    in_use: bool = False
    owner_key: Any = None


class LastReaderSlotPool:
    """Bounded GPU double-buffer manager with immediate single-slot reclamation on final reader."""

    def __init__(
        self,
        slot_shape: tuple[int, ...],
        *,
        n_slots: int = 2,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        if n_slots < 1:
            raise ValueError(f"n_slots must be >= 1, got {n_slots}")
        self.slot_shape = tuple(int(d) for d in slot_shape)
        self.n_slots = int(n_slots)
        self.dtype = dtype
        self.device = torch.device(device)
        self._slots: list[_SlotState] = [
            _SlotState(
                slot_id=i,
                k_buf=torch.empty(self.slot_shape, dtype=dtype, device=self.device),
                v_buf=torch.empty(self.slot_shape, dtype=dtype, device=self.device),
            )
            for i in range(self.n_slots)
        ]
        self.peak_active_slots = 0
        self.total_acquisitions = 0
        self.total_reclamations = 0

    @property
    def pool_bytes(self) -> int:
        return sum(
            s.k_buf.numel() * s.k_buf.element_size() + s.v_buf.numel() * s.v_buf.element_size()
            for s in self._slots
        )

    @property
    def active_slots(self) -> int:
        return sum(1 for s in self._slots if s.in_use)

    def acquire(self, owner_key: Any, *, reader_count: int = 1) -> int:
        if reader_count < 1:
            raise ValueError(f"reader_count must be >= 1, got {reader_count}")
        for slot in self._slots:
            if not slot.in_use:
                slot.in_use = True
                slot.ref_count = int(reader_count)
                slot.owner_key = owner_key
                self.total_acquisitions += 1
                self.peak_active_slots = max(self.peak_active_slots, self.active_slots)
                return slot.slot_id
        raise RuntimeError(
            f"LastReaderSlotPool exhausted (n_slots={self.n_slots}); "
            f"active_owners={[s.owner_key for s in self._slots]}"
        )

    def get_buffers(self, slot_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        slot = self._slots[slot_id]
        if not slot.in_use:
            raise RuntimeError(f"Slot {slot_id} is not currently acquired")
        return slot.k_buf, slot.v_buf

    def pin_reader(self, slot_id: int) -> int:
        slot = self._slots[slot_id]
        if not slot.in_use:
            raise RuntimeError(f"Cannot pin reclaimed slot {slot_id}")
        slot.ref_count += 1
        return slot.ref_count

    def release_reader(self, slot_id: int) -> bool:
        """Decrement reader refcount and immediately reclaim the slot when ref_count reaches 0."""
        slot = self._slots[slot_id]
        if not slot.in_use or slot.ref_count <= 0:
            raise RuntimeError(f"Slot {slot_id} is already free (in_use={slot.in_use}, ref_count={slot.ref_count})")
        slot.ref_count -= 1
        if slot.ref_count == 0:
            slot.in_use = False
            slot.owner_key = None
            self.total_reclamations += 1
            return True
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "n_slots": self.n_slots,
            "slot_shape": list(self.slot_shape),
            "dtype": str(self.dtype),
            "active_slots": self.active_slots,
            "peak_active_slots": self.peak_active_slots,
            "total_acquisitions": self.total_acquisitions,
            "total_reclamations": self.total_reclamations,
            "pool_bytes": self.pool_bytes,
            "pool_mib": self.pool_bytes / (1024**2),
        }


# ---------------------------------------------------------------------------
# Bounded Pinned Ring Buffer + Async Layer Prefetcher (L1 Paged -> L2 Ring -> L3)
# ---------------------------------------------------------------------------


@dataclass
class _RingSlot:
    slot_id: int
    k_cpu: torch.Tensor
    v_cpu: torch.Tensor
    k_scale_cpu: torch.Tensor | None
    v_scale_cpu: torch.Tensor | None
    k_gpu: torch.Tensor
    v_gpu: torch.Tensor
    k_scale_gpu: torch.Tensor | None
    v_scale_gpu: torch.Tensor | None
    ready_event: Any = None
    h2d_done_event: Any = None
    consumed_event: Any = None
    in_use: bool = False
    key: Any = None


class BoundedPinnedRingBuffer:
    """Bounded L2 Pinned Ring + L3 GPU Staging Ring for layer-pipelined async H2D."""

    def __init__(
        self,
        *,
        max_tokens: int,
        heads: int,
        head_dim: int,
        mode: Literal["bf16", "int8"] = "int8",
        group_size: int = 32,
        n_slots: int = 4,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.mode = mode
        self.group_size = int(group_size)
        self.n_slots = max(2, int(n_slots))
        self.device = torch.device(device)
        self._is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.copy_stream = torch.cuda.Stream(device=self.device, priority=-1) if self._is_cuda else None
        pin = self._is_cuda
        num_groups = self.head_dim // self.group_size

        self._slots: list[_RingSlot] = []
        self._inflight: dict[Any, tuple[int, int]] = {}  # key -> (slot_id, seq_len)
        self.h2d_bytes = 0
        self.prefetch_count = 0

        kv_shape = (1, self.max_tokens, self.heads, self.head_dim)
        sc_shape = (1, self.max_tokens, self.heads, num_groups)
        for i in range(self.n_slots):
            if mode == "int8":
                k_cpu = torch.empty(kv_shape, dtype=torch.int8, pin_memory=pin)
                v_cpu = torch.empty(kv_shape, dtype=torch.int8, pin_memory=pin)
                ks_cpu = torch.empty(sc_shape, dtype=torch.float16, pin_memory=pin)
                vs_cpu = torch.empty(sc_shape, dtype=torch.float16, pin_memory=pin)
                k_gpu = torch.empty(kv_shape, dtype=torch.int8, device=self.device)
                v_gpu = torch.empty(kv_shape, dtype=torch.int8, device=self.device)
                ks_gpu = torch.empty(sc_shape, dtype=torch.float16, device=self.device)
                vs_gpu = torch.empty(sc_shape, dtype=torch.float16, device=self.device)
            else:
                k_cpu = torch.empty(kv_shape, dtype=torch.bfloat16, pin_memory=pin)
                v_cpu = torch.empty(kv_shape, dtype=torch.bfloat16, pin_memory=pin)
                ks_cpu = vs_cpu = None
                k_gpu = torch.empty(kv_shape, dtype=torch.bfloat16, device=self.device)
                v_gpu = torch.empty(kv_shape, dtype=torch.bfloat16, device=self.device)
                ks_gpu = vs_gpu = None
            self._slots.append(
                _RingSlot(
                    slot_id=i,
                    k_cpu=k_cpu,
                    v_cpu=v_cpu,
                    k_scale_cpu=ks_cpu,
                    v_scale_cpu=vs_cpu,
                    k_gpu=k_gpu,
                    v_gpu=v_gpu,
                    k_scale_gpu=ks_gpu,
                    v_scale_gpu=vs_gpu,
                )
            )

    @property
    def ring_cpu_bytes(self) -> int:
        total = 0
        for s in self._slots:
            total += s.k_cpu.numel() * s.k_cpu.element_size() + s.v_cpu.numel() * s.v_cpu.element_size()
            if s.k_scale_cpu is not None and s.v_scale_cpu is not None:
                total += s.k_scale_cpu.numel() * s.k_scale_cpu.element_size()
                total += s.v_scale_cpu.numel() * s.v_scale_cpu.element_size()
        return total

    @property
    def ring_gpu_bytes(self) -> int:
        return self.ring_cpu_bytes

    def _acquire_slot(self, key: Any) -> _RingSlot:
        for slot in self._slots:
            if not slot.in_use:
                slot.in_use = True
                slot.key = key
                return slot
        raise RuntimeError(f"BoundedPinnedRingBuffer exhausted (n_slots={self.n_slots})")

    def prefetch(self, key: Any, payload: Any) -> None:
        """Stage a Host Paged BF16 tuple or PreRopeInt8KV into a pinned slot and launch async H2D."""
        if key in self._inflight:
            return
        slot = self._acquire_slot(key)

        if self.mode == "int8":
            assert isinstance(payload, PreRopeInt8KV)
            seq_len = int(payload.seq_len)
            if seq_len > self.max_tokens:
                raise ValueError(f"seq_len={seq_len} exceeds max_tokens={self.max_tokens}")
            already_pinned = bool(
                self._is_cuda
                and payload.k_int8.device.type == "cpu"
                and payload.k_int8.is_pinned()
                and payload.v_int8.is_pinned()
                and payload.k_scale.is_pinned()
                and payload.v_scale.is_pinned()
            )
            self.h2d_bytes += payload.compressed_bytes
            if self._is_cuda and self.copy_stream is not None:
                if already_pinned:
                    k_src, v_src = payload.k_int8, payload.v_int8
                    ks_src, vs_src = payload.k_scale, payload.v_scale
                else:
                    if slot.h2d_done_event is not None:
                        slot.h2d_done_event.synchronize()
                    slot.k_cpu[:, :seq_len].copy_(payload.k_int8)
                    slot.v_cpu[:, :seq_len].copy_(payload.v_int8)
                    assert slot.k_scale_cpu is not None and slot.v_scale_cpu is not None
                    slot.k_scale_cpu[:, :seq_len].copy_(payload.k_scale)
                    slot.v_scale_cpu[:, :seq_len].copy_(payload.v_scale)
                    k_src, v_src = slot.k_cpu[:, :seq_len], slot.v_cpu[:, :seq_len]
                    ks_src, vs_src = slot.k_scale_cpu[:, :seq_len], slot.v_scale_cpu[:, :seq_len]

                with torch.cuda.stream(self.copy_stream):
                    if slot.consumed_event is not None:
                        self.copy_stream.wait_event(slot.consumed_event)
                    slot.k_gpu[:, :seq_len].copy_(k_src, non_blocking=True)
                    slot.v_gpu[:, :seq_len].copy_(v_src, non_blocking=True)
                    assert slot.k_scale_gpu is not None and slot.v_scale_gpu is not None
                    slot.k_scale_gpu[:, :seq_len].copy_(ks_src, non_blocking=True)
                    slot.v_scale_gpu[:, :seq_len].copy_(vs_src, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
                    slot.ready_event = ev
                    slot.h2d_done_event = ev
            else:
                slot.k_gpu[:, :seq_len].copy_(payload.k_int8)
                slot.v_gpu[:, :seq_len].copy_(payload.v_int8)
                assert slot.k_scale_gpu is not None and slot.v_scale_gpu is not None
                slot.k_scale_gpu[:, :seq_len].copy_(payload.k_scale)
                slot.v_scale_gpu[:, :seq_len].copy_(payload.v_scale)
        else:
            k_cpu_src, v_cpu_src = payload
            seq_len = int(k_cpu_src.shape[1])
            if seq_len > self.max_tokens:
                raise ValueError(f"seq_len={seq_len} exceeds max_tokens={self.max_tokens}")
            already_pinned = bool(
                self._is_cuda and k_cpu_src.device.type == "cpu" and k_cpu_src.is_pinned() and v_cpu_src.is_pinned()
            )
            self.h2d_bytes += int(
                k_cpu_src.numel() * k_cpu_src.element_size() + v_cpu_src.numel() * v_cpu_src.element_size()
            )
            if self._is_cuda and self.copy_stream is not None:
                if already_pinned:
                    k_src, v_src = k_cpu_src, v_cpu_src
                else:
                    if slot.h2d_done_event is not None:
                        slot.h2d_done_event.synchronize()
                    slot.k_cpu[:, :seq_len].copy_(k_cpu_src)
                    slot.v_cpu[:, :seq_len].copy_(v_cpu_src)
                    k_src, v_src = slot.k_cpu[:, :seq_len], slot.v_cpu[:, :seq_len]

                with torch.cuda.stream(self.copy_stream):
                    if slot.consumed_event is not None:
                        self.copy_stream.wait_event(slot.consumed_event)
                    slot.k_gpu[:, :seq_len].copy_(k_src, non_blocking=True)
                    slot.v_gpu[:, :seq_len].copy_(v_src, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
                    slot.ready_event = ev
                    slot.h2d_done_event = ev
            else:
                slot.k_gpu[:, :seq_len].copy_(k_cpu_src)
                slot.v_gpu[:, :seq_len].copy_(v_cpu_src)

        self._inflight[key] = (slot.slot_id, seq_len)
        self.prefetch_count += 1

    def wait_ready(self, key: Any, fallback_payload: Any = None) -> tuple[int, Any]:
        """Make compute stream wait for async H2D completion and return (slot_id, device_views)."""
        if key not in self._inflight:
            if fallback_payload is None:
                raise KeyError(f"Missing prefetched key {key!r}")
            self.prefetch(key, fallback_payload)
        slot_id, seq_len = self._inflight[key]
        slot = self._slots[slot_id]
        if self._is_cuda and slot.ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
        if self.mode == "int8":
            assert slot.k_scale_gpu is not None and slot.v_scale_gpu is not None
            view = PreRopeInt8KV(
                k_int8=slot.k_gpu[:, :seq_len],
                k_scale=slot.k_scale_gpu[:, :seq_len],
                v_int8=slot.v_gpu[:, :seq_len],
                v_scale=slot.v_scale_gpu[:, :seq_len],
                layout="qwen",
                group_size=self.group_size,
                scale_dtype=torch.float16,
                shape=(1, seq_len, self.heads, self.head_dim),
            )
            return slot_id, view
        return slot_id, (slot.k_gpu[:, :seq_len], slot.v_gpu[:, :seq_len])

    def release(self, key: Any) -> None:
        item = self._inflight.pop(key, None)
        if item is None:
            return
        slot_id, _ = item
        slot = self._slots[slot_id]
        if self._is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            slot.consumed_event = ev
        slot.in_use = False
        slot.key = None
        slot.ready_event = None
