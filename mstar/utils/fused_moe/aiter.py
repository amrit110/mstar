"""AITER fused MoE dispatch and ``moe_backend`` kernel-table selection.

``aiter.fused_moe`` runs CK two-stage or asm kernels on expert weights pre-shuffled into
16x16 tiles. :class:`~mstar.model.components.moe.FusedExperts.process_weights_after_loading`
resolves ``moe_backend`` (``"auto"``, ``"triton"``, or ``"aiter"``) against the
``moe_backend`` kernel table, shuffles qualifying bf16 weights once after loading, and
routes forward dispatch through ``mstar::aiter_fused_moe``.

Layers that skip rows (expert parallelism, ``mask_padding``) or bind expert LoRA deltas
run on Triton, which supports both. Nothing here runs on NVIDIA CUDA.
"""

from __future__ import annotations

import functools
from typing import Literal

import torch
from torch import nn

from mstar.kernels.registry import Impl, KernelOp, Target, Tolerance, on_reset, register

MOE_BACKENDS = ("auto", "triton", "aiter")
MoeBackend = Literal["auto", "triton", "aiter"]

# Architectures with CK/asm fused_moe support in AITER.
AITER_MOE_ARCHS = frozenset({"gfx942", "gfx950"})

# CK's two-stage MoE GEMMs tile the intermediate dimension by 128; 16x16 bf16
# weight shuffling and MFMA loads require hidden_size divisible by 32.
_INTER_ALIGN = 128
_HIDDEN_ALIGN = 32
_SHUFFLE_LAYOUT = (16, 16)
_SHUFFLE_ATTRS = ("is_shuffled", "aiter_shuffle_layout", "aiter_shuffle_is_guinterleave")


def validate_moe_backend(value: str, *, name: str = "moe_backend") -> MoeBackend:
    """Validate a ``moe_backend`` setting ('auto' | 'triton' | 'aiter')."""
    if value not in MOE_BACKENDS:
        raise ValueError(f"{name} must be one of {MOE_BACKENDS}, got {value!r}")
    return value  # type: ignore[return-value]


@functools.cache
def _have_aiter() -> bool:
    """True when AMD AITER's fused_moe and shuffle_weight actually import."""
    try:
        from aiter.fused_moe import fused_moe  # noqa: F401
        from aiter.ops.shuffle import shuffle_weight  # noqa: F401
    except Exception:
        return False
    return True


on_reset(_have_aiter.cache_clear)


def _aiter_unavailable(target: Target) -> str | None:
    from mstar.platforms import current_platform

    if not current_platform.is_rocm():
        return "AITER fused MoE requires ROCm"
    if target.device.type != "cuda":
        return f"AITER fused MoE requires a GPU tensor, got {target.device.type}"
    arch = current_platform.arch(target.device)
    if arch not in AITER_MOE_ARCHS:
        return (
            f"AITER fused MoE requires architecture in {sorted(AITER_MOE_ARCHS)}, "
            f"got {arch!r}"
        )
    if target.dtype != torch.bfloat16:
        return f"AITER fused MoE requires bfloat16 weights, got {target.dtype}"
    num_experts = target.shape["E"]
    n_dim = target.shape["N"]
    k_dim = target.shape["K"]
    top_k = target.shape["top_k"]
    if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        return f"AITER fused MoE requires 0 < top_k <= E, got top_k={top_k}, E={num_experts}"
    if n_dim <= 0 or n_dim % (2 * _INTER_ALIGN) != 0:
        return (
            f"AITER fused MoE requires positive per-rank intermediate divisible by {_INTER_ALIGN}, "
            f"got {n_dim // 2}"
        )
    if k_dim <= 0 or k_dim % _HIDDEN_ALIGN != 0:
        return (
            f"AITER fused MoE requires positive hidden_size divisible by {_HIDDEN_ALIGN}, "
            f"got {k_dim}"
        )
    if not _have_aiter():
        return "aiter is not importable"
    return None


MOE_BACKEND = register(KernelOp(
    name="moe_backend",
    shape=("E", "N", "K", "top_k"),
    bucket=None,
    impls=(
        Impl(
            "triton",
            doc="Triton fused MoE (mstar.utils.fused_moe); deterministic, supports EP, "
                "mask_padding and expert LoRA",
        ),
        Impl(
            "aiter",
            check=_aiter_unavailable,
            tolerance=Tolerance(2e-2),
            doc="AMD AITER fused_moe on 16x16 pre-shuffled bf16 weights; ROCm only, "
                "not bitwise repeatable",
        ),
    ),
    doc="routed-expert MoE implementation by per-rank shape (E experts, N = 2 * inter, "
        "K = hidden, top_k); one '*' row per shape because weight shuffling is fixed at load",
    sweep_dtypes=(),
))


@torch.library.custom_op("mstar::aiter_fused_moe", mutates_args=())
def aiter_fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    from aiter.fused_moe import fused_moe

    # AITER inspects these tensor attributes to select pre-shuffled kernels; wrappers
    # inside a compiled graph may drop Python attributes, so restore them here.
    for weight in (w1, w2):
        weight.is_shuffled = True
        if not hasattr(weight, "aiter_shuffle_layout"):
            weight.aiter_shuffle_layout = _SHUFFLE_LAYOUT
        if not hasattr(weight, "aiter_shuffle_is_guinterleave"):
            weight.aiter_shuffle_is_guinterleave = False
    return fused_moe(hidden_states, w1, w2, topk_weights, topk_ids)


@aiter_fused_moe.register_fake
def _aiter_fused_moe_fake(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


def shuffle_aiter_weights(w1: nn.Parameter, w2: nn.Parameter) -> None:
    """Validate and shuffle ``(gate_up_proj, down_proj)`` into AITER's 16x16 layout,
    preserving AITER's shuffle metadata attributes on each Parameter.

    Both shuffled tensors are materialized before either Parameter is replaced,
    so a failure mid-shuffle never leaves ``w1`` and ``w2`` in mixed layouts.
    """
    if w1.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"AITER fused MoE expects 3D expert weights, got w1={tuple(w1.shape)} and w2={tuple(w2.shape)}"
        )
    e1, n1, k1 = w1.shape
    e2, k2, inter2 = w2.shape
    if e1 != e2 or n1 != 2 * inter2 or k1 != k2:
        raise ValueError(
            f"AITER fused MoE expects w1=(E, 2*inter, K) and w2=(E, K, inter), "
            f"got w1={tuple(w1.shape)} and w2={tuple(w2.shape)}"
        )
    if inter2 <= 0 or inter2 % _INTER_ALIGN != 0:
        raise ValueError(
            f"AITER fused MoE requires positive per-rank intermediate divisible by {_INTER_ALIGN}, "
            f"got {inter2}"
        )
    if k1 <= 0 or k1 % _HIDDEN_ALIGN != 0:
        raise ValueError(
            f"AITER fused MoE requires positive hidden_size divisible by {_HIDDEN_ALIGN}, "
            f"got {k1}"
        )
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError(
            f"AITER fused MoE requires bfloat16 weights, got w1={w1.dtype} and w2={w2.dtype}"
        )

    from aiter.ops.shuffle import shuffle_weight

    w1_shuf = shuffle_weight(w1.data, layout=_SHUFFLE_LAYOUT)
    w2_shuf = shuffle_weight(w2.data, layout=_SHUFFLE_LAYOUT)

    for param, shuffled in ((w1, w1_shuf), (w2, w2_shuf)):
        param.data = shuffled
        for attr in _SHUFFLE_ATTRS:
            if hasattr(shuffled, attr):
                setattr(param, attr, getattr(shuffled, attr))


def resolve_moe_backend(
    *,
    backend: str,
    num_experts: int,
    num_local_experts: int,
    local_inter: int,
    hidden_size: int,
    top_k: int | None,
    dtype: torch.dtype,
    device: torch.device,
    skips_rows: bool = False,
    has_expert_lora: bool = False,
) -> str:
    """Resolve ``backend`` ('auto' | 'triton' | 'aiter') to 'triton' or 'aiter'.

    Explicit ``'aiter'`` raises :class:`ValueError` when a prerequisite is not met.
    ``'auto'`` consults the ``moe_backend`` kernel table on ROCm and falls back to
    ``'triton'`` otherwise.
    """
    backend = validate_moe_backend(backend)
    if backend == "triton":
        return "triton"

    reason: str | None = None
    shape: dict[str, int] | None = None
    if num_local_experts != num_experts:
        reason = "AITER fused MoE does not support expert parallelism"
    elif skips_rows:
        reason = "AITER fused MoE does not support skip_invalid / mask_padding"
    elif has_expert_lora:
        reason = "AITER fused MoE does not support expert LoRA deltas"
    elif device.type != "cuda":
        reason = f"AITER fused MoE requires a GPU tensor, got {device.type}"
    elif top_k is None:
        reason = "AITER fused MoE requires num_experts_per_tok"
    else:
        shape = {
            "E": int(num_experts),
            "N": int(2 * local_inter),
            "K": int(hidden_size),
            "top_k": int(top_k),
        }
        reason = MOE_BACKEND.impl("aiter").unavailable(Target(device=device, dtype=dtype, shape=shape))

    if reason is not None:
        if backend == "aiter":
            raise ValueError(reason)
        return "triton"

    if backend == "aiter":
        return "aiter"

    assert shape is not None
    entry = MOE_BACKEND.lookup(dtype, shape, device)
    if entry is None:
        return "triton"
    return entry.rows[0][1].impl
