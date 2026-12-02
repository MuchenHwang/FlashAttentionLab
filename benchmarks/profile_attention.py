"""Single-attention-call target used inside Nsight Systems or Compute."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))

import torch

from flashattentionlab.attention import flash_attention, naive_attention
from flashattentionlab.benchmark import NVTX_RANGE
from flashattentionlab.triton_flash_attention import TritonFlashAttention


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--implementation",
        choices=("naive", "flash_attention", "triton"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run this target with NVIDIA access")

    torch.manual_seed(2026)
    shape = (args.batch_size, args.heads, args.sequence_length, args.head_dim)
    q = torch.randn(shape, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    if args.implementation == "flash_attention":
        attention = flash_attention
    elif args.implementation == "naive":
        attention = naive_attention
    else:
        attention = TritonFlashAttention(
            block_m=args.block_m,
            block_n=args.block_n,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
        )

    with torch.inference_mode():
        for _ in range(args.warmup):
            attention(q, k, v)
        torch.cuda.synchronize()

        # The synchronize has to happen *inside* the NVTX range: kernel
        # launches are asynchronous, so without it the GPU-side work would
        # be timestamped outside the range and Nsight Systems would filter
        # every kernel out.
        torch.cuda.nvtx.range_push(NVTX_RANGE)
        output = attention(q, k, v)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()

    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("Attention output contains NaN or Inf")


if __name__ == "__main__":
    main()
