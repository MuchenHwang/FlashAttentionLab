from __future__ import annotations

import unittest

import torch

from flashattentionlab.attention import (
    flash_attention,
    naive_attention,
    reference_attention,
)


class AttentionCorrectnessTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(17)
        shape = (2, 3, 32, 16)
        self.q = torch.randn(shape)
        self.k = torch.randn(shape)
        self.v = torch.randn(shape)

    def test_naive_matches_reference(self) -> None:
        expected = reference_attention(self.q, self.k, self.v)
        actual = naive_attention(self.q, self.k, self.v)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_causal_naive_matches_reference(self) -> None:
        expected = reference_attention(self.q, self.k, self.v, is_causal=True)
        actual = naive_attention(self.q, self.k, self.v, is_causal=True)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_output_shape(self) -> None:
        actual = naive_attention(self.q, self.k, self.v)
        self.assertEqual(actual.shape, self.q.shape)

    def test_flash_requires_cuda(self) -> None:
        with self.assertRaises(RuntimeError):
            flash_attention(self.q, self.k, self.v)


if __name__ == "__main__":
    unittest.main()
