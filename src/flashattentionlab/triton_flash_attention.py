"""A simplified tiled Flash Attention forward kernel written in Triton."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attention_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    output_ptr,
    stride_q_bh,
    stride_q_n,
    stride_q_d,
    stride_k_bh,
    stride_k_n,
    stride_k_d,
    stride_v_bh,
    stride_v_n,
    stride_v_d,
    stride_o_bh,
    stride_o_n,
    stride_o_d,
    N: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    query_block = tl.program_id(0)
    batch_head = tl.program_id(1)

    offsets_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        q_ptr
        + batch_head * stride_q_bh
        + offsets_m[:, None] * stride_q_n
        + offsets_d[None, :] * stride_q_d
    )
    q = tl.load(
        q_ptrs,
        mask=(offsets_m[:, None] < N) & (offsets_d[None, :] < D),
        other=0.0,
    )

    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    log2_e = 1.4426950408889634

    for key_start in range(0, N, BLOCK_N):
        key_offsets = key_start + offsets_n
        k_ptrs = (
            k_ptr
            + batch_head * stride_k_bh
            + offsets_d[:, None] * stride_k_d
            + key_offsets[None, :] * stride_k_n
        )
        k = tl.load(
            k_ptrs,
            mask=(offsets_d[:, None] < D) & (key_offsets[None, :] < N),
            other=0.0,
        )

        scores = tl.dot(q, k) * (SCALE * log2_e)
        scores = tl.where(key_offsets[None, :] < N, scores, -float("inf"))
        block_max = tl.maximum(row_max, tl.max(scores, axis=1))

        probabilities = tl.exp2(scores - block_max[:, None])
        correction = tl.exp2(row_max - block_max)
        row_sum = row_sum * correction + tl.sum(probabilities, axis=1)

        v_ptrs = (
            v_ptr
            + batch_head * stride_v_bh
            + key_offsets[:, None] * stride_v_n
            + offsets_d[None, :] * stride_v_d
        )
        v = tl.load(
            v_ptrs,
            mask=(key_offsets[:, None] < N) & (offsets_d[None, :] < D),
            other=0.0,
        )
        accumulator = (
            accumulator * correction[:, None]
            + tl.dot(probabilities.to(tl.float16), v)
        )
        row_max = block_max

    output = accumulator / row_sum[:, None]
    output_ptrs = (
        output_ptr
        + batch_head * stride_o_bh
        + offsets_m[:, None] * stride_o_n
        + offsets_d[None, :] * stride_o_d
    )
    tl.store(
        output_ptrs,
        output,
        mask=(offsets_m[:, None] < N) & (offsets_d[None, :] < D),
    )


@dataclass(frozen=True)
class TritonKernelResources:
    registers_per_thread: int | None
    register_spills: int | None
    shared_memory_bytes: int | None
    num_warps: int | None
    num_stages: int | None
    max_threads: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TritonFlashAttention:
    """Callable Triton implementation with per-shape compiled-kernel caching."""

    def __init__(
        self,
        *,
        block_m: int = 64,
        block_n: int = 64,
        num_warps: int = 4,
        num_stages: int = 2,
    ) -> None:
        for name, value in (("block_m", block_m), ("block_n", block_n)):
            if value < 16 or value & (value - 1):
                raise ValueError(f"{name} must be a power of two and at least 16")
        if num_warps not in (1, 2, 4, 8, 16):
            raise ValueError("num_warps must be one of 1, 2, 4, 8, or 16")
        if num_stages < 1:
            raise ValueError("num_stages must be at least 1")

        self.block_m = block_m
        self.block_n = block_n
        self.num_warps = num_warps
        self.num_stages = num_stages
        self._compiled: dict[tuple[Any, ...], Any] = {}
        self._last_key: tuple[Any, ...] | None = None

    def _validate(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        if q.ndim != 4:
            raise ValueError(f"Expected q with shape [B, H, N, D], got {tuple(q.shape)}")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("q, k, and v must have identical shapes")
        if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
            raise ValueError("This Triton kernel currently requires FP16 q, k, and v")
        if q.device != k.device or q.device != v.device:
            raise ValueError("q, k, and v must be on the same device")
        if q.shape[-1] < 16:
            raise ValueError("Head dimension must be at least 16")

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        self._validate(q, k, v)

        batch_size, heads, sequence_length, head_dim = q.shape
        q_3d = q.reshape(batch_size * heads, sequence_length, head_dim)
        k_3d = k.reshape(batch_size * heads, sequence_length, head_dim)
        v_3d = v.reshape(batch_size * heads, sequence_length, head_dim)
        output = torch.empty_like(q_3d)
        block_d = triton.next_power_of_2(head_dim)
        grid = (triton.cdiv(sequence_length, self.block_m), batch_size * heads)
        scale = head_dim**-0.5
        key = (
            batch_size,
            heads,
            sequence_length,
            head_dim,
            q.dtype,
            q.device.index,
            self.block_m,
            self.block_n,
            self.num_warps,
            self.num_stages,
        )

        if key not in self._compiled:
            compiled = _flash_attention_forward_kernel.warmup(
                q_3d,
                k_3d,
                v_3d,
                output,
                q_3d.stride(0),
                q_3d.stride(1),
                q_3d.stride(2),
                k_3d.stride(0),
                k_3d.stride(1),
                k_3d.stride(2),
                v_3d.stride(0),
                v_3d.stride(1),
                v_3d.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                N=sequence_length,
                D=head_dim,
                SCALE=scale,
                BLOCK_M=self.block_m,
                BLOCK_N=self.block_n,
                BLOCK_D=block_d,
                grid=grid,
                num_warps=self.num_warps,
                num_stages=self.num_stages,
            )
            self._compiled[key] = compiled

        _flash_attention_forward_kernel[grid](
            q_3d,
            k_3d,
            v_3d,
            output,
            q_3d.stride(0),
            q_3d.stride(1),
            q_3d.stride(2),
            k_3d.stride(0),
            k_3d.stride(1),
            k_3d.stride(2),
            v_3d.stride(0),
            v_3d.stride(1),
            v_3d.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            N=sequence_length,
            D=head_dim,
            SCALE=scale,
            BLOCK_M=self.block_m,
            BLOCK_N=self.block_n,
            BLOCK_D=block_d,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        self._last_key = key
        return output.reshape(batch_size, heads, sequence_length, head_dim)

    def resources(self) -> TritonKernelResources:
        if self._last_key is None:
            raise RuntimeError("The kernel has not been launched")
        compiled = self._compiled[self._last_key]
        metadata = getattr(compiled, "metadata", None)
        return TritonKernelResources(
            registers_per_thread=getattr(compiled, "n_regs", None),
            register_spills=getattr(compiled, "n_spills", None),
            shared_memory_bytes=getattr(metadata, "shared", None),
            num_warps=getattr(metadata, "num_warps", None),
            num_stages=getattr(metadata, "num_stages", None),
            max_threads=getattr(compiled, "n_max_threads", None),
        )
