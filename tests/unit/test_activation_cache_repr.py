"""Regression coverage for ActivationCache's key-only representation."""

from unittest.mock import patch

import torch

from transformer_lens.ActivationCache import ActivationCache


def test_repr_includes_keys_without_formatting_tensors():
    cache = ActivationCache(
        {
            "blocks.0.hook_resid_pre": torch.ones(2),
            "blocks.1.attn.hook_pattern": torch.zeros(3),
        },
        model=None,
    )

    with patch.object(torch.Tensor, "__repr__", side_effect=AssertionError("tensor repr called")):
        representation = repr(cache)

    assert "blocks.0.hook_resid_pre" in representation
    assert "blocks.1.attn.hook_pattern" in representation
