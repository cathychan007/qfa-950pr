"""Opt-in single-request 950PR MXFP8 attention with a fused sigmoid gate."""
from importlib import import_module


def implementation(n, h, hk, prefix, *, use_l0=True):
    """Select the tested long path only for TP2 with no history."""
    if (h, hk, prefix) == (8, 1, 0) and n % 512 == 0 and 1024 <= n <= 32768:
        if use_l0:
            if n == 32768:
                return "cv123"
            if n >= 2048:
                return "cv75"
            return "cv36" if n == 1024 else "cv37"
        if n >= 4096:
            return "cv26"
    return "cv16"


def plan_prefill(q, qs, cache, block_table, gate, *, prefix=0, padded_tokens=None, use_l0=True):
    """Return a launch closure. Rebuild for new storage or a different page mapping."""
    if q.ndim != 3 or q.shape[-1] != 256 or len(cache) != 4 or cache[0].ndim != 5:
        raise ValueError("Expected TND queries with D=256 and four PA_NZ tensors")
    name = implementation(q.shape[0], q.shape[1], cache[0].shape[1], prefix, use_l0=use_l0)
    kernel = import_module(name)
    return kernel.plan_prefill(q, qs, cache, block_table, gate, prefix=prefix,
                               padded_tokens=padded_tokens)
