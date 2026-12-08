"""AITER fused MoE dispatch for AMD Instinct GPUs.

``aiter.fused_moe`` runs CK two-stage or asm kernels on expert weights
pre-shuffled into 16x16 tiles. ``prepare_aiter_moe`` shuffles qualifying
``ParallelSparseMoeBlock`` weights once after loading and marks their
``FusedExperts`` to route through ``mstar::aiter_fused_moe``.

Layers that skip rows (expert parallelism, ``mask_padding``) or attach expert
LoRA deltas stay on Triton, which supports both. Nothing here runs on CUDA.
"""

from __future__ import annotations

import functools
import importlib.util
import logging
from typing import NamedTuple

import torch
from torch import nn

from mstar.kernels.table import device_key

logger = logging.getLogger(__name__)

# CK's two-stage MoE GEMMs tile the intermediate dimension by 128.
_INTER_ALIGN = 128


class AiterMoEProblem(NamedTuple):
    """Per-rank expert GEMM geometry for AITER auto-selection."""

    num_experts: int
    intermediate_size: int
    hidden_size: int
    top_k: int


# Expert geometries where AITER's fused MoE beats Triton with its tuned table,
# keyed by ``DeviceKey.stems()[0]`` (GPU model).
# Qwen3-Omni Thinker (E=128, I=768, H=2048, top_k=8):
# - MI325X: +4-16% from 2 to 4096 tokens (-3% at 1).
# - MI300X: +2-6% at T=4..256, +32% at T=512 (tie at T=1..2).
_QWEN3_OMNI_THINKER = AiterMoEProblem(num_experts=128, intermediate_size=768, hidden_size=2048, top_k=8)

AITER_PROBLEMS: dict[str, frozenset[AiterMoEProblem]] = {
    "AMD_Instinct_MI300X": frozenset({_QWEN3_OMNI_THINKER}),
    "AMD_Instinct_MI325X": frozenset({_QWEN3_OMNI_THINKER}),
}


@torch.library.custom_op("mstar::aiter_fused_moe", mutates_args=())
def aiter_fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    from aiter.fused_moe import fused_moe

    # AITER inspects is_shuffled to choose kernels; the attribute may not
    # survive a compiled graph, so restore it on weights shuffled by prepare_aiter_moe.
    w1.is_shuffled = True
    w2.is_shuffled = True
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


@functools.cache
def _have_aiter() -> bool:
    return importlib.util.find_spec("aiter") is not None


@functools.cache
def _log_auto_aiter(problem: AiterMoEProblem) -> None:
    logger.info(
        "fused MoE: auto runs AITER for E=%d, N=%d, K=%d, top_k=%d",
        problem.num_experts, 2 * problem.intermediate_size, problem.hidden_size, problem.top_k,
    )


def should_use_aiter(
    problem: AiterMoEProblem,
    *,
    skips_rows: bool = False,
    device: torch.device | int | None = None,
) -> bool:
    """Whether ``problem`` should run on AITER's fused MoE on this device."""
    from mstar.platforms import current_platform

    if skips_rows or not current_platform.is_rocm():
        return False
    if problem.intermediate_size % _INTER_ALIGN:
        return False
    key = device_key(device)
    if key is None or problem not in AITER_PROBLEMS.get(key.stems()[0], ()):
        return False
    if not _have_aiter():
        return False
    _log_auto_aiter(problem)
    return True


def prepare_aiter_moe(module: nn.Module, *, skips_rows: bool = False, force: bool = False) -> int:
    """Shuffle qualifying ``ParallelSparseMoeBlock`` expert weights in place
    for AITER fused MoE. Returns the number of blocks prepared."""
    from mstar.model.components.moe import ParallelSparseMoeBlock

    prepared = 0
    shuffle_weight = None
    for sub in module.modules():
        if not isinstance(sub, ParallelSparseMoeBlock):
            continue
        experts = sub.experts
        if experts._aiter_moe or experts.num_local_experts != experts.num_experts:
            continue
        w1, w2 = experts.gate_up_proj, experts.down_proj
        if not w1.is_cuda or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            continue
        local_inter = w2.shape[2]
        gate = getattr(sub, "gate", None)
        top_k = getattr(gate, "top_k", getattr(sub, "top_k", None))
        if top_k is None or local_inter % _INTER_ALIGN:
            continue
        problem = AiterMoEProblem(
            num_experts=experts.num_experts,
            intermediate_size=local_inter,
            hidden_size=experts.hidden_size,
            top_k=int(top_k),
        )
        if not force and not should_use_aiter(problem, skips_rows=skips_rows, device=w1.device):
            continue
        if shuffle_weight is None:
            from aiter.ops.shuffle import shuffle_weight as _shuffle_weight

            shuffle_weight = _shuffle_weight
        w1.data = shuffle_weight(w1.data, layout=(16, 16))
        w2.data = shuffle_weight(w2.data, layout=(16, 16))
        experts._aiter_moe = True
        prepared += 1
    return prepared
