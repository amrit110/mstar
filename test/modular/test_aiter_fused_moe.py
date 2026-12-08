"""Tests for AITER fused MoE auto-selection and ROCm parity on Qwen3-Omni Thinker shapes."""

from __future__ import annotations

import copy

import pytest
import torch

from mstar import platforms
from mstar.kernels.table import DeviceKey
from mstar.model.components.moe import ParallelSparseMoeBlock
from mstar.platforms import CudaPlatform, RocmPlatform
from mstar.utils.fused_moe import aiter as aiter_moe
from mstar.utils.fused_moe.aiter import AiterMoEProblem, prepare_aiter_moe, should_use_aiter

THINKER = AiterMoEProblem(num_experts=128, intermediate_size=768, hidden_size=2048, top_k=8)
TALKER = AiterMoEProblem(num_experts=128, intermediate_size=384, hidden_size=1024, top_k=6)


def test_aiter_auto_selects_thinker_on_mi300x_and_mi325x(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    monkeypatch.setattr(aiter_moe, "_have_aiter", lambda: True)
    for name in ("AMD Instinct MI300X", "AMD Instinct MI325X"):
        monkeypatch.setattr(aiter_moe, "device_key", lambda dev=None, n=name: DeviceKey(n, "gfx942"))
        assert should_use_aiter(THINKER)
        assert not should_use_aiter(THINKER, skips_rows=True)
        assert not should_use_aiter(TALKER)

    monkeypatch.setattr(aiter_moe, "device_key", lambda dev=None: DeviceKey("AMD Instinct MI250X", "gfx90a"))
    assert not should_use_aiter(THINKER)

    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    assert not should_use_aiter(THINKER)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and platforms.current_platform.is_rocm()),
    reason="ROCm GPU required",
)
def test_aiter_fused_moe_matches_triton_and_captures_on_rocm():
    torch.manual_seed(0)
    block = ParallelSparseMoeBlock(
        hidden_size=2048,
        moe_intermediate_size=768,
        num_experts=128,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    ).to("cuda", torch.bfloat16)
    with torch.no_grad():
        block.experts.gate_up_proj.normal_(std=2048**-0.5)
        block.experts.down_proj.normal_(std=768**-0.5)
        block.gate.weight.normal_(std=2048**-0.5)

    aiter_block = copy.deepcopy(block)
    assert prepare_aiter_moe(aiter_block) == 1
    assert aiter_block.experts._aiter_moe

    for tokens in (1, 4, 16, 64):
        x = torch.randn(tokens, 2048, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            ref = block(x)
            out = aiter_block(x)
        rel = float((out.float() - ref.float()).norm() / ref.float().norm())
        assert rel < 0.02, f"tokens={tokens}: rel_err={rel}"

    # Verify HIP graph capture and replay
    static_x = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        eager_out = aiter_block(static_x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = aiter_block(static_x)
        graph.replay()
        torch.cuda.synchronize()
    rel = float((captured.float() - eager_out.float()).norm() / eager_out.float().norm())
    assert rel < 0.01
