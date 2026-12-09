"""AITER fused MoE parity, HIP graph capture/replay, and ``torch.compile`` tests on AMD ROCm.

Runs on AMD ROCm ``gfx942``/``gfx950`` GPUs with ``aiter`` installed by pinning
``moe_backend="aiter"`` (so GPUs without a shipped ``moe_backend`` table entry still run
instead of failing). Compares both AITER and Triton against an fp32 naive per-expert
reference, verifies HIP graph replay on new inputs and new routing, and covers
``mstar::aiter_fused_moe`` and its fake under ``torch.compile``.

    pytest test/rocm/test_aiter_fused_moe.py
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from mstar.platforms import current_platform
from mstar.utils.fused_moe.aiter import AITER_MOE_ARCHS

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and current_platform.is_rocm()
        and current_platform.arch() in AITER_MOE_ARCHS
    ),
    reason=f"AITER fused MoE runs on AMD ROCm {sorted(AITER_MOE_ARCHS)} GPUs",
)

DEV = torch.device("cuda")
THINKER = dict(hidden_size=2048, moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8)


@pytest.fixture(autouse=True)
def _require_aiter():
    pytest.importorskip("aiter")
    torch.manual_seed(0)


def _rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))


def _reference_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
) -> torch.Tensor:
    """fp32 per-expert SwiGLU reference matching ``test/rocm/test_fused_moe.py``."""
    out = torch.zeros(x.shape[0], w2.shape[1], device=x.device, dtype=torch.float32)
    x32 = x.float()
    for expert in selected_experts.unique().tolist():
        rows, slots = torch.where(selected_experts == expert)
        gate, up = (x32[rows] @ w1[expert].float().T).chunk(2, dim=-1)
        y = (F.silu(gate) * up) @ w2[expert].float().T
        out.index_add_(0, rows, y * routing_weights[rows, slots, None].float())
    return out


def _make_thinker_pair(*, fused_softmax_topk: bool = False):
    from mstar.model.components.moe import ParallelSparseMoeBlock, TopKRouter
    from mstar.model.utils import process_weights_after_loading

    triton_block = ParallelSparseMoeBlock(
        **THINKER,
        norm_topk_prob=True,
        moe_backend="triton",
        router=TopKRouter(
            THINKER["hidden_size"],
            THINKER["num_experts"],
            THINKER["num_experts_per_tok"],
            norm_topk_prob=True,
            fused_softmax_topk=fused_softmax_topk,
        ),
    ).to(DEV, torch.bfloat16)
    with torch.no_grad():
        triton_block.experts.gate_up_proj.normal_(std=THINKER["hidden_size"] ** -0.5)
        triton_block.experts.down_proj.normal_(std=THINKER["moe_intermediate_size"] ** -0.5)
        triton_block.gate.weight.normal_(std=THINKER["hidden_size"] ** -0.5)

    aiter_block = copy.deepcopy(triton_block)
    aiter_block.experts.moe_backend = "aiter"
    process_weights_after_loading(triton_block, DEV)
    process_weights_after_loading(aiter_block, DEV)
    assert not triton_block.experts._aiter_moe
    assert aiter_block.experts._aiter_moe
    return triton_block, aiter_block


@pytest.mark.parametrize("tokens", [1, 4, 16, 64, 512])
def test_aiter_error_against_fp32_reference_tracks_triton(tokens):
    """Both Triton and AITER are scored against the same fp32 naive reference on identical
    routing; AITER's relative error stays bounded relative to Triton's."""
    triton_block, aiter_block = _make_thinker_pair()
    g = torch.Generator(device=DEV).manual_seed(100 + tokens)
    x = torch.randn(tokens, THINKER["hidden_size"], device=DEV, dtype=torch.bfloat16, generator=g)

    with torch.no_grad():
        weights, ids, _ = triton_block.gate(x)
        ref = _reference_moe(
            x,
            triton_block.experts.gate_up_proj,
            triton_block.experts.down_proj,
            weights,
            ids,
        )
        triton_out = triton_block.experts(x, weights, ids)
        aiter_out = aiter_block.experts(x, weights, ids)

    assert torch.isfinite(aiter_out).all()
    triton_err = _rel(triton_out, ref)
    aiter_err = _rel(aiter_out, ref)
    assert aiter_err <= max(2.0 * triton_err, 5e-3), (
        f"tokens={tokens}: aiter_err={aiter_err:.4e}, triton_err={triton_err:.4e}"
    )


@pytest.mark.parametrize("tokens", [1, 16, 64])
def test_aiter_hip_graph_capture_replays_new_inputs_and_routing(tokens):
    """Capture with one input/routing, write new inputs (and new routing) into the static
    buffers, replay, and compare against eager execution."""
    _, aiter_block = _make_thinker_pair(fused_softmax_topk=True)
    g0 = torch.Generator(device=DEV).manual_seed(10 + tokens)
    static_x = torch.randn(tokens, THINKER["hidden_size"], device=DEV, dtype=torch.bfloat16, generator=g0)

    # Warm up on a side stream before capture so AITER JIT/workspace init completes.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(2):
            aiter_block(static_x)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        captured_out = aiter_block(static_x)
    torch.cuda.synchronize()
    initial_out = captured_out.clone()

    for seed in (1000 + tokens, 2000 + tokens):
        g = torch.Generator(device=DEV).manual_seed(seed)
        new_x = torch.randn(tokens, THINKER["hidden_size"], device=DEV, dtype=torch.bfloat16, generator=g)
        static_x.copy_(new_x)
        graph.replay()
        torch.cuda.synchronize()
        with torch.no_grad():
            eager_out = aiter_block(new_x)
        assert _rel(captured_out, initial_out) > 0.1, "replayed graph did not read new inputs"
        rel = _rel(captured_out, eager_out)
        # AITER bf16 fused_moe accumulates via atomic bf16 adds (~5e-3 call-to-call variance at T=1).
        assert rel < 1e-2, f"tokens={tokens}, seed={seed}: replay vs eager rel={rel:.4e}"

    # Direct custom-op capture with explicit new routing weights and expert ids.
    from mstar.utils.fused_moe.aiter import aiter_fused_moe

    w1, w2 = aiter_block.experts.gate_up_proj, aiter_block.experts.down_proj
    with torch.no_grad():
        sw, si, _ = aiter_block.gate.route(static_x, None, int32_ids=True)
        sw, si = sw.clone(), si.clone()
        aiter_fused_moe(static_x, w1, w2, sw, si)
        torch.cuda.synchronize()
        op_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(op_graph):
            op_out = aiter_fused_moe(static_x, w1, w2, sw, si)
        g = torch.Generator(device=DEV).manual_seed(3000 + tokens)
        nx = torch.randn(tokens, THINKER["hidden_size"], device=DEV, dtype=torch.bfloat16, generator=g)
        nw, ni, _ = aiter_block.gate.route(nx, None, int32_ids=True)
        static_x.copy_(nx)
        sw.copy_(nw)
        si.copy_(ni)
        op_graph.replay()
        torch.cuda.synchronize()
        eager_op = aiter_fused_moe(nx, w1, w2, nw, ni)
    assert _rel(op_out, eager_op) < 5e-3
    del graph, op_graph


def test_aiter_fused_moe_compiles_with_fullgraph():
    """Cover ``mstar::aiter_fused_moe`` and its fake under ``torch.compile(fullgraph=True)``."""
    torch._dynamo.reset()
    _, aiter_block = _make_thinker_pair(fused_softmax_topk=True)
    compiled_block = torch.compile(aiter_block, fullgraph=True)

    for tokens in (1, 4, 16):
        g = torch.Generator(device=DEV).manual_seed(400 + tokens)
        x = torch.randn(tokens, THINKER["hidden_size"], device=DEV, dtype=torch.bfloat16, generator=g)
        with torch.no_grad():
            eager = aiter_block(x)
            compiled = compiled_block(x)
        assert torch.isfinite(compiled).all()
        rel = _rel(compiled, eager)
        assert rel < 5e-3, f"tokens={tokens}: compiled vs eager rel={rel:.4e}"
