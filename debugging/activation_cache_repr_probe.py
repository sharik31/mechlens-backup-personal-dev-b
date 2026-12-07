"""Measure ActivationCache repr on CPU, excluding cache construction and output rendering.

Run from the repository root with:
    uv run python debugging/activation_cache_repr_probe.py
"""

import platform
import statistics
import sys
import timeit
from pathlib import Path

import torch

# Ensure this checkout, rather than an installed copy, supplies ActivationCache.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_lens.ActivationCache import ActivationCache


def make_cache(key_count: int, elements_per_tensor: int) -> ActivationCache:
    """Make independent CPU tensors; their contents are irrelevant to repr."""
    tensors = {
        f"blocks.{i:05d}.hook_resid_pre": torch.empty(elements_per_tensor) for i in range(key_count)
    }
    return ActivationCache(tensors, model=None)


def measure(label: str, key_count: int, elements_per_tensor: int) -> None:
    cache = make_cache(key_count, elements_per_tensor)
    output = repr(cache)
    timer = timeit.Timer(lambda: repr(cache))
    number, _ = timer.autorange()
    samples = timer.repeat(repeat=7, number=number)
    median_us = statistics.median(samples) / number * 1_000_000
    tensor_bytes = sum(t.numel() * t.element_size() for t in cache.cache_dict.values())
    print(
        f"{label:18} keys={key_count:5} elements/tensor={elements_per_tensor:8} "
        f"tensor_MiB={tensor_bytes / 2**20:8.2f} repr_chars={len(output):7} "
        f"median_us={median_us:10.2f} loops={number}"
    )


def main() -> None:
    print(f"Python {platform.python_version()}, torch {torch.__version__}, CPU")
    print("Median of 7 timeit batches; construction and rendering excluded.")
    measure("small tensors", 64, 1)
    measure("large tensors", 64, 262_144)
    measure("more keys", 640, 1)
    measure("many more keys", 6_400, 1)


if __name__ == "__main__":
    main()
