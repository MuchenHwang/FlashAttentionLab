"""Reproducible attention and GPU hardware experiments."""

from flashattentionlab.attention import (
    flash_attention,
    make_compiled_attention,
    naive_attention,
    reference_attention,
)
from flashattentionlab.triton_flash_attention import TritonFlashAttention

__all__ = [
    "flash_attention",
    "make_compiled_attention",
    "naive_attention",
    "reference_attention",
    "TritonFlashAttention",
]


def main() -> None:
    print("FlashAttentionLab: run a command in benchmarks/ to start an experiment.")
