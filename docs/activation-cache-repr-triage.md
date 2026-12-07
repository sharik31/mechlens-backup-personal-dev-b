# ActivationCache repr triage

## Report and scope

The available GitHub notification for #1126 says: “Printing a large cache hangs the notebook. Could repr be truncated?” It provides no reproduction, model, version, device, cache dimensions, timings, or exact expression. The notification identifies `TransformerLensOrg/TransformerLens`, but GitHub currently identifies [that repository's #1126](https://github.com/TransformerLensOrg/TransformerLens/pull/1126) as an unrelated pull request, “Attention cleanup.” The backup repository does not have an accessible #1126. The notification is therefore the only report text verified here; the full original issue and its intended repository are not established.

This investigation uses `sharik31/mechlens-backup-personal-dev-b` at base commit `33387b7def1ead3a8cba532a729da5599e875873`, plus the probe and test on `investigate/activation-cache-repr-1126`.

## What the wrapper formats

In [`ActivationCache.__repr__`](../transformer_lens/ActivationCache.py), the implementation is:

```python
return f"ActivationCache with keys {list(self.cache_dict.keys())}"
```

The method builds a list of every cache key and formats those keys. It does not format the cached tensor values or the model. Its time, temporary list, and output grow with the number and lengths of keys; tensor storage size alone does not make this method traverse tensor data. `print(cache)` uses `str(cache)`, which falls back to this `__repr__`. Normal IPython plain-text display also uses the object's representation, though notebook extensions or custom formatters can change display behavior.

This is different from printing or displaying `cache.cache_dict` or a cached tensor, which can invoke tensor formatting. Constructing a cache with `run_with_cache` also runs the model and captures activations before a completed cache can be displayed. Those paths and notebook output rendering were not measured by this probe.

## Measurements

The [probe](../debugging/activation_cache_repr_probe.py) imports the real class from this checkout and creates separate CPU `torch.empty` tensors. It times only `repr(cache)`, after construction, and reports the median of seven `timeit` batches. Python 3.12.16 and PyTorch 2.10.0+cu128 were used on CPU. The output was generated as a string, not rendered in a notebook. The measurements below are from the original run; timings vary by machine and load.

| Keys | Elements per tensor | Total tensor size | Repr characters | Median per call |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 256 bytes | 2,010 | 3.51 µs |
| 64 | 262,144 | 64 MiB | 2,010 | 3.71 µs |
| 640 | 1 | 2.5 KiB | 19,866 | 30.35 µs |
| 6,400 | 1 | 25 KiB | 198,426 | 299.55 µs |

The first two cases use the same keys while increasing tensor size by 262,144 times. The later cases increase key count with small tensors. This supports the source-level expectation for these synthetic cases; it is not a benchmark of model inference, GPU behavior, real notebook rendering, or the reporter's unknown workload.

## Separate hook-registration observation

[`HookPoint.add_hook`](../transformer_lens/hook_points.py) contains a comment that `partial.__repr__()` can be extremely slow when its arguments contain large objects, as can happen with cached tensors. During hook registration, the code avoids formatting the `partial`'s arguments when naming the wrapped forward hook: it formats `hook.func` and uses an ellipsis; the backward wrapper does likewise. Caching hooks can be constructed with `partial` in `HookedRootModule`.

That comment concerns a distinct hook-registration path, not `ActivationCache.__repr__`. No measurement here establishes that it caused the reported hang, or that the current avoidance resolves the reporter's case.

## Validation and conclusion

The new [regression test](../tests/unit/test_activation_cache_repr.py) uses real tensors, checks that both key names appear, and makes tensor `__repr__` raise if called. It passed (`1 passed, 226 warnings`). It does not test IPython display, GPU tensors, or timing.

The existing `tests/acceptance/test_activation_cache.py` initially produced `42 failed, 228 warnings` while loading models: the configured SOCKS proxy required the missing `socksio` package. A retry with `OMP_NUM_THREADS=1 uv run --with socksio pytest tests/acceptance/test_activation_cache.py -q --tb=short` passed: `42 passed, 230 warnings in 97.18s`. `--with socksio` supplied a temporary dependency without changing project dependencies. These acceptance tests exercise cache functionality, not the reported notebook hang. The earlier broader `make test-pr` run did not complete; its `test_fill_missing_keys` failure occurred while loading GPT-2 configuration through the same missing SOCKS dependency.

**Conclusion: no actual wrapper-repr hang or tensor-size-dependent repr bug was reproduced.** The wrapper can generate a long string if there are many or long keys, but the measured cases do not establish a problematic threshold. Do not change the representation or introduce truncation on this evidence alone.

The next useful reproduction is the reporter's exact installed version or commit, notebook frontend and extensions, device, model and input, cache key count, and exact expression. Time a completed `run_with_cache` separately from `repr(cache)` and notebook display; compare `cache`, `cache.cache_dict`, and an individual tensor. Record repr length and whether the delay is string generation, tensor formatting, cache creation, or frontend rendering. Synchronize accelerator work when timing model execution.

## Draft reply — not posted

> Thanks for the report. In the revision we inspected, `ActivationCache.__repr__` formats the cache's keys, rather than its tensor values. A CPU probe with 64 keys measured 3.51 µs for tiny tensors and 3.71 µs for 64 MiB of tensors; increasing to 6,400 keys produced a 198,426-character representation and took 299.55 µs. We haven't reproduced a notebook hang. Could you share a minimal reproducer, such as a small snippet or notebook cell that triggers the hang, along with the TransformerLens version or commit, notebook environment, model and input, device, number of cache keys, and the exact expression you displayed? Timing cache creation, `repr(cache)`, and notebook display separately would help identify the slow path.
