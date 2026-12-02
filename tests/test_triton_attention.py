from __future__ import annotations

import unittest

import torch

from flashattentionlab.attention import reference_attention
from flashattentionlab.triton_flash_attention import TritonFlashAttention


class TritonAttentionValidationTest(unittest.TestCase):
    def test_invalid_tile_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TritonFlashAttention(block_m=24)

    @unittest.skipUnless(torch.cuda.is_available(), "Triton GPU test requires CUDA")
    def test_triton_matches_fp32_reference(self) -> None:
        torch.manual_seed(24)
        shape = (1, 2, 256, 64)
        q = torch.randn(shape, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        expected = reference_attention(q, k, v)
        actual = TritonFlashAttention(
            block_m=64,
            block_n=64,
            num_warps=4,
            num_stages=2,
        )(q, k, v)
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
