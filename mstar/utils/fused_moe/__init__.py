"""Fused Triton-kernel MoE path.

Replaces the naive per-expert Python loop in
:func:`mstar.model.components.moe.dispatch_experts_fused` with a
grouped-GEMM implementation adapted from sglang's ``fused_moe_triton``.

:func:`fused_experts` covers the bf16 / fp16 unquantized path;
:func:`fused_experts_fp8` covers block-scaled FP8 W8A8 (GLM-5.2's
fp8-resident experts).  If triton is not installed the import fails and
callers fall back to the naive dispatch.  The token-alignment step uses a
vendored CUDA kernel (JIT-built on first use) with a torch fallback.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "moe_sum_reduce_triton": "mstar.utils.fused_moe.kernels",
    "MoeAlignment": "mstar.utils.fused_moe.runner",
    "fused_experts": "mstar.utils.fused_moe.runner",
    "fused_experts_fp8": "mstar.utils.fused_moe.runner",
    "moe_block_m": "mstar.utils.fused_moe.runner",
}

__all__ = ["MoeAlignment", "fused_experts", "fused_experts_fp8", "moe_block_m", "moe_sum_reduce_triton"]


def __getattr__(name: str):
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name), name)
    globals()[name] = value
    return value
