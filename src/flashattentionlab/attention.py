"""Attention implementations used by the benchmark suite."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _validate_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.ndim != 4:
        raise ValueError(f"Expected q with shape [B, H, N, D], got {tuple(q.shape)}")
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "q, k, and v must have identical shapes; "
            f"got {tuple(q.shape)}, {tuple(k.shape)}, and {tuple(v.shape)}"
        )
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            f"q, k, and v must share a dtype; got {q.dtype}, {k.dtype}, and {v.dtype}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")


def _causal_mask(sequence_length: int, device: torch.device) -> torch.Tensor:
    return torch.ones(
        (sequence_length, sequence_length),
        dtype=torch.bool,
        device=device,
    ).triu(diagonal=1)


def naive_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute standard attention while materializing the full score matrix."""
    _validate_qkv(q, k, v)
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    if is_causal:
        scores = scores.masked_fill(_causal_mask(q.shape[-2], q.device), float("-inf"))

    probabilities = torch.softmax(scores, dim=-1)
    return torch.matmul(probabilities, v)


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute a FP32 reference one head at a time to reduce peak memory."""
    _validate_qkv(q, k, v)
    output = torch.empty_like(q, dtype=torch.float32)
    scale = q.shape[-1] ** -0.5
    mask = _causal_mask(q.shape[-2], q.device) if is_causal else None

    for batch_index in range(q.shape[0]):
        for head_index in range(q.shape[1]):
            q_head = q[batch_index, head_index].float()
            k_head = k[batch_index, head_index].float()
            v_head = v[batch_index, head_index].float()
            scores = torch.matmul(q_head, k_head.transpose(-2, -1)) * scale
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            probabilities = torch.softmax(scores, dim=-1)
            output[batch_index, head_index] = torch.matmul(probabilities, v_head)

    return output


def make_compiled_attention():
    """Compile the explicit naive implementation without changing its algorithm."""
    return torch.compile(naive_attention, fullgraph=True)


def make_fused_naive_attention():
    """Compile the naive implementation with Inductor's attention pattern match disabled.

    By default Inductor recognises the ``matmul -> scale -> softmax -> matmul``
    pattern and replaces it wholesale with ``scaled_dot_product_attention``, so
    the "compiled" variant actually runs a flash attention kernel. Disabling the
    pattern matcher isolates *operator fusion alone*: the elementwise scale and
    the softmax are fused into one Triton kernel, but the N x N score matrix is
    still materialised in HBM.

    Two subtleties make this less trivial than it looks:

    * ``torch.compile`` is lazy and recompiles whenever the input shape
      changes, so the setting has to hold for *every* compilation of this
      function, not just the first one. It is therefore turned off for the rest
      of the process.
    * The Inductor FX graph cache is keyed by the graph, not by the config, so a
      cached pattern-matched artifact would otherwise be reused here and this
      variant would silently run flash attention instead. The variant therefore
      gets its own cache directory.
    """
    import torch._inductor.config as inductor_config

    def _naive(q, k, v, *, is_causal=False):
        # A distinct function object keeps this variant's compilation cache
        # entry separate from the pattern-matched one.
        return naive_attention(q, k, v, is_causal=is_causal)

    inductor_config.pattern_matcher = False
    inductor_config.force_disable_caches = True
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
        tempfile.gettempdir(), "torchinductor_fused_naive"
    )

    return torch.compile(_naive, fullgraph=True)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run SDPA with the Flash Attention backend explicitly selected."""
    _validate_qkv(q, k, v)
    if q.device.type != "cuda":
        raise RuntimeError("The Flash Attention backend requires a CUDA tensor")

    with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=q.shape[-1] ** -0.5,
        )
