"""CPU tests for AITER fused MoE selection, ``moe_backend`` kernel table, EP/mask_padding
loading, expert LoRA fallback/refusal, atomic shuffling, and router alignment/cast avoidance.

ROCm GPU parity, HIP graph capture/replay, and ``torch.compile`` tests live in
``test/rocm/test_aiter_fused_moe.py``.
"""

from __future__ import annotations

import builtins
import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from mstar import platforms
from mstar.distributed.base import ShardingConfig
from mstar.distributed.communication import CommGroup
from mstar.engine.precision import NodePrecision
from mstar.engine.resources.lora.config import LoraSpec, LoraTarget
from mstar.engine.resources.lora.pool import LoraAdapterPool
from mstar.kernels import registry, table
from mstar.kernels.table import DeviceKey
from mstar.model.base import nodes_with_expert_lora
from mstar.model.components import (
    FusedExperts,
    MoeParallelConfig,
    ParallelSparseMoeBlock,
    TopKRouter,
    instantiate_moe_block,
    moe,
)
from mstar.model.components.lora.modules import bind_module_lora, module_lora_spec
from mstar.model.qwen3_omni import qwen3_omni_model as qom
from mstar.model.qwen3_omni.components.thinker import Qwen3OmniThinkerModel
from mstar.model.qwen3_omni.config import Qwen3OmniModelConfig
from mstar.model.utils import process_weights_after_loading
from mstar.platforms import CudaPlatform, RocmPlatform
from mstar.utils.fused_moe import aiter as aiter_moe
from mstar.utils.fused_moe.aiter import (
    MOE_BACKEND,
    aiter_fused_moe,
    resolve_moe_backend,
    shuffle_aiter_weights,
)
from mstar.validation.resources import _expert_lora_with_aiter_moe
from mstar.worker.engine_manager import _accepts_kwarg

GPU = torch.device("cuda", 0)
THINKER = dict(num_experts=128, num_local_experts=128, local_inter=768, hidden_size=2048, top_k=8)
TALKER = dict(num_experts=128, num_local_experts=128, local_inter=384, hidden_size=1024, top_k=6)


@pytest.fixture(autouse=True)
def _reset_kernel_registry(monkeypatch):
    monkeypatch.delenv(table.TABLES_ENV, raising=False)
    registry.reset_lookups()
    yield
    registry.reset_lookups()


def _on_rocm_gpu(monkeypatch, name: str = "AMD Instinct MI300X", arch: str = "gfx942", have_aiter: bool = True):
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    monkeypatch.setattr(RocmPlatform, "arch", lambda self, device=None: arch)
    monkeypatch.setattr(aiter_moe, "_have_aiter", lambda: have_aiter)
    monkeypatch.setattr(registry, "device_key", lambda device=None: DeviceKey(name, arch))
    registry.reset_lookups()


def _write_moe_backend_table(
    tmp_path,
    *,
    device: str = "AMD Instinct MI300X",
    stem: str = "AMD_Instinct_MI300X",
    shape: dict[str, int] | None = None,
    impl: str = "aiter",
) -> None:
    path = tmp_path / "moe_backend" / f"{stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "format": 2,
        "op": "moe_backend",
        "entries": [{
            "dtype": "bfloat16",
            "shape": shape or {"E": 128, "N": 1536, "K": 2048, "top_k": 8},
            "provenance": {"device": device, "date": "2026-12-08", "harness": "test"},
            "rows": {"*": {"impl": impl}},
        }],
    }))


def _install_fake_aiter_shuffle(monkeypatch, shuffle_fn):
    fake_shuffle_mod = SimpleNamespace(shuffle_weight=shuffle_fn)
    fake_ops_mod = SimpleNamespace(shuffle=fake_shuffle_mod)
    fake_aiter_mod = SimpleNamespace(ops=fake_ops_mod)
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops", fake_ops_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", fake_shuffle_mod)


# ---------------------------------------------------------------------------
# moe_backend KernelOp, default Triton policy, MSTAR_KERNEL_TABLES & validation
# ---------------------------------------------------------------------------


def test_moe_backend_helpers_are_defined_once():
    from mstar.model.components import moe_parallel

    assert moe.validate_moe_backend is aiter_moe.validate_moe_backend
    assert moe_parallel.validate_moe_backend is aiter_moe.validate_moe_backend


def test_moe_backend_defaults_to_triton_and_honors_table_entries(monkeypatch, tmp_path):
    op = registry.get_op("moe_backend")
    assert op is MOE_BACKEND
    assert op.shape == ("E", "N", "K", "top_k")
    assert op.bucket is None
    assert [impl.name for impl in op.impls] == ["triton", "aiter"]
    assert op.sweep_dtypes == ()

    # With no shipped moe_backend entry, auto stays on deterministic Triton everywhere.
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI355X", "gfx950")
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    registry.reset_lookups()
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"

    # When a moe_backend table is provided via MSTAR_KERNEL_TABLES, auto honors matching entries.
    _write_moe_backend_table(tmp_path)
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "aiter"
    # Unmatched shapes (Talker, TP2) stay on Triton.
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **TALKER) == "triton"
    assert (
        resolve_moe_backend(
            backend="auto", dtype=torch.bfloat16, device=GPU, **{**THINKER, "local_inter": 384},
        )
        == "triton"
    )
    # Non-bf16, skipped rows, EP, expert LoRA, and CPU stay on Triton under auto.
    assert resolve_moe_backend(backend="auto", dtype=torch.float16, device=GPU, **THINKER) == "triton"
    assert (
        resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, skips_rows=True, **THINKER)
        == "triton"
    )
    assert (
        resolve_moe_backend(
            backend="auto", dtype=torch.bfloat16, device=GPU, **{**THINKER, "num_local_experts": 64},
        )
        == "triton"
    )
    assert (
        resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, has_expert_lora=True, **THINKER)
        == "triton"
    )
    assert (
        resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=torch.device("cpu"), **THINKER)
        == "triton"
    )

    # Other AMD GPUs and NVIDIA CUDA stay on Triton under auto even with the MI300X table set.
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI250X", "gfx90a")
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"

    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    registry.reset_lookups()
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"


def test_moe_backend_overrides_and_validation(monkeypatch, tmp_path):
    _write_moe_backend_table(tmp_path)
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    # Explicit triton overrides an AITER table entry without uninstalling AITER.
    assert resolve_moe_backend(backend="triton", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"

    # A triton table row also keeps auto on Triton.
    _write_moe_backend_table(tmp_path, impl="triton")
    registry.reset_lookups()
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"

    # Explicit aiter works on supported ROCm archs (gfx942, gfx950) without a table entry.
    monkeypatch.delenv(table.TABLES_ENV, raising=False)
    for name, arch in (("AMD Instinct MI300X", "gfx942"), ("AMD Instinct MI355X", "gfx950")):
        _on_rocm_gpu(monkeypatch, name, arch)
        assert resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, **THINKER) == "aiter"

    # Explicit aiter fails loudly on unsupported ROCm archs (e.g. gfx90a).
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI250X", "gfx90a")
    with pytest.raises(ValueError, match="architecture"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, **THINKER)

    # Explicit aiter fails loudly when any prerequisite or geometry constraint is violated.
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    with pytest.raises(ValueError, match="expert parallelism"):
        resolve_moe_backend(
            backend="aiter", dtype=torch.bfloat16, device=GPU, **{**THINKER, "num_local_experts": 64},
        )
    with pytest.raises(ValueError, match="skip_invalid"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, skips_rows=True, **THINKER)
    with pytest.raises(ValueError, match="expert LoRA"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, has_expert_lora=True, **THINKER)
    with pytest.raises(ValueError, match="bfloat16"):
        resolve_moe_backend(backend="aiter", dtype=torch.float16, device=GPU, **THINKER)
    with pytest.raises(ValueError, match="divisible by 128"):
        resolve_moe_backend(
            backend="aiter", dtype=torch.bfloat16, device=GPU, **{**THINKER, "local_inter": 96},
        )
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        resolve_moe_backend(
            backend="aiter", dtype=torch.bfloat16, device=GPU, **{**THINKER, "hidden_size": 48},
        )
    with pytest.raises(ValueError, match="0 < top_k <= E"):
        resolve_moe_backend(
            backend="aiter", dtype=torch.bfloat16, device=GPU, **{**THINKER, "top_k": 256},
        )
    with pytest.raises(ValueError, match="GPU"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=torch.device("cpu"), **THINKER)

    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942", have_aiter=False)
    assert resolve_moe_backend(backend="auto", dtype=torch.bfloat16, device=GPU, **THINKER) == "triton"
    with pytest.raises(ValueError, match="aiter is not importable"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, **THINKER)

    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    with pytest.raises(ValueError, match="ROCm"):
        resolve_moe_backend(backend="aiter", dtype=torch.bfloat16, device=GPU, **THINKER)

    with pytest.raises(ValueError, match="ep_config.moe_backend"):
        MoeParallelConfig.from_yaml({"moe_backend": "invalid"})
    with pytest.raises(ValueError, match="moe_backend"):
        FusedExperts(num_experts=4, hidden_size=16, intermediate_size=16, moe_backend="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# instantiate_moe_block & Thinker loading with ep_config / mask_padding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("parallel", ["tp", "ep"])
@pytest.mark.parametrize("mask_padding", [False, True])
def test_instantiate_moe_block_propagates_skips_rows_and_backend(monkeypatch, tmp_path, parallel, mask_padding):
    _write_moe_backend_table(tmp_path)
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    cfg = MoeParallelConfig(parallel=parallel, mask_padding=mask_padding)
    group = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1]) if parallel == "ep" else None
    with torch.device("meta"):
        block = instantiate_moe_block(
            hidden_size=2048,
            num_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=768,
            comm_group=group,
            moe_parallel=cfg,
        )
    expect_skip = parallel == "ep" or mask_padding
    assert block.experts._skips_rows is expect_skip
    assert block.experts.moe_backend == "auto"
    assert block.experts.num_experts_per_tok == 8
    chosen = resolve_moe_backend(
        backend=block.experts.moe_backend,
        num_experts=block.experts.num_experts,
        num_local_experts=block.experts.num_local_experts,
        local_inter=block.experts.down_proj.shape[2],
        hidden_size=block.experts.hidden_size,
        top_k=block.experts.num_experts_per_tok,
        dtype=torch.bfloat16,
        device=GPU,
        skips_rows=block.experts._skips_rows,
    )
    assert chosen == ("triton" if expect_skip else "aiter")


@pytest.mark.parametrize(
    "section",
    [
        {"parallel": "ep", "moe_backend": "aiter"},
        {"mask_padding": True, "moe_backend": "aiter"},
    ],
)
def test_ep_config_rejects_aiter_with_ep_or_mask_padding(section):
    with pytest.raises(ValueError, match="moe_backend='aiter'"):
        MoeParallelConfig.from_yaml(section)


def _tiny_thinker_config(
    moe_backend: str = "auto",
    *,
    hidden_size: int = 64,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 16,
) -> Qwen3OmniModelConfig:
    cfg = Qwen3OmniModelConfig()
    tc = cfg.thinker_text
    tc.vocab_size, tc.hidden_size, tc.num_hidden_layers = 32, hidden_size, 2
    tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim = 2, 1, 32
    tc.num_experts = num_experts
    tc.num_experts_per_tok = num_experts_per_tok
    tc.moe_intermediate_size = moe_intermediate_size
    tc.moe_backend = moe_backend
    return cfg


def _patch_thinker_loader(monkeypatch, *, materialize_on_cpu: bool = False):
    import mstar.model.loader.iterators as iters
    import mstar.model.qwen3_omni.submodules as subs

    seen_models = []
    monkeypatch.setattr(iters, "iter_safetensors_shards", lambda *a, **k: iter(()))
    monkeypatch.setattr(
        subs,
        "ThinkerSubmodule",
        lambda *, thinker_model, config: seen_models.append(thinker_model) or thinker_model,
    )
    monkeypatch.setattr(
        Qwen3OmniThinkerModel,
        "checkpoint_rules",
        lambda self: SimpleNamespace(prefix="thinker.", load=lambda model, weights: list(weights)),
    )
    if materialize_on_cpu:
        real_materialize = qom.materialize
        monkeypatch.setattr(
            qom,
            "materialize",
            lambda module, precision, device, **kwargs: real_materialize(module, precision, "cpu", **kwargs),
        )
    return seen_models


@pytest.mark.parametrize(
    "moe_parallel",
    [
        None,
        MoeParallelConfig(parallel="ep"),
        MoeParallelConfig(mask_padding=True),
        MoeParallelConfig(parallel="ep", mask_padding=True),
        MoeParallelConfig(moe_backend="triton"),
    ],
)
def test_thinker_submodule_loads_with_ep_and_mask_padding_configs(monkeypatch, moe_parallel):
    """``_create_thinker_submodule`` runs generic ``process_weights_after_loading`` and
    accepts every ``MoeParallelConfig`` without crashing on CPU, NVIDIA, or ROCm."""
    seen_models = _patch_thinker_loader(monkeypatch)
    group = (
        CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1])
        if moe_parallel is not None and moe_parallel.parallel == "ep"
        else None
    )
    fake_self = SimpleNamespace(config=_tiny_thinker_config(), local_dir="/nonexistent")
    loaded = qom.Qwen3OmniModel._create_thinker_submodule(
        fake_self, "cpu", NodePrecision(None), tp_group=group, moe_parallel=moe_parallel,
    )
    assert seen_models == [loaded]
    expect_skip = moe_parallel is not None and (moe_parallel.parallel == "ep" or moe_parallel.mask_padding)
    expect_backend = moe_parallel.moe_backend if moe_parallel is not None else "auto"
    for layer in loaded.model.layers:
        assert layer.mlp.experts._skips_rows is expect_skip
        assert layer.mlp.experts.moe_backend == expect_backend
        assert not layer.mlp.experts._aiter_moe


def test_thinker_submodule_invokes_fused_experts_post_load_hook(monkeypatch):
    """Fails if ``_create_thinker_submodule`` stops calling ``process_weights_after_loading``."""
    _patch_thinker_loader(monkeypatch)
    called_on = []
    real_hook = FusedExperts.process_weights_after_loading

    def spy_hook(self, device=None):
        called_on.append((self, device))
        return real_hook(self, device)

    monkeypatch.setattr(FusedExperts, "process_weights_after_loading", spy_hook)
    fake_self = SimpleNamespace(config=_tiny_thinker_config(), local_dir="/nonexistent")
    loaded = qom.Qwen3OmniModel._create_thinker_submodule(fake_self, "cpu", NodePrecision(None))

    expected_experts = [layer.mlp.experts for layer in loaded.model.layers]
    assert [m for m, _ in called_on] == expected_experts
    assert all(dev == torch.device("cpu") for _, dev in called_on)


def test_model_config_moe_backend_flows_to_thinker_and_ep_config_overrides():
    cfg = _tiny_thinker_config(moe_backend="triton")
    with torch.device("meta"):
        default_model = Qwen3OmniThinkerModel(cfg)
        override_model = Qwen3OmniThinkerModel(cfg, moe_parallel=MoeParallelConfig(moe_backend="aiter"))
    assert all(layer.mlp.experts.moe_backend == "triton" for layer in default_model.model.layers)
    assert all(layer.mlp.experts.moe_backend == "aiter" for layer in override_model.model.layers)


# ---------------------------------------------------------------------------
# Expert LoRA handling (end-to-end auto fallback + explicit aiter refusal)
# ---------------------------------------------------------------------------


def _build_expert_lora_spec(cfg: Qwen3OmniModelConfig, *, include_experts: bool = True):
    spec = module_lora_spec(
        lambda group: Qwen3OmniThinkerModel(cfg, comm_group=group),
        nodes={"Thinker"},
        root_path="model",
    )
    if include_experts:
        all_targets = sorted({*spec.targets, *spec.dropped_targets})
        spec.apply_yaml_overrides(targets=all_targets)
        assert "experts_gate_up_proj" in spec.targets
        assert "experts_down_proj" in spec.targets
    else:
        assert "experts_gate_up_proj" not in spec.targets
        assert "experts_down_proj" not in spec.targets
    return spec


def test_thinker_load_and_expert_lora_bind_end_to_end(monkeypatch, tmp_path):
    """Real ``_create_thinker_submodule`` -> ``process_weights_after_loading`` -> ``bind_module_lora``
    flow on a ROCm MI300X stand-in with a matching ``moe_backend`` table entry:

    - Without expert LoRA under ``auto``: AITER shuffles weights (proving the table hit is live).
    - With expert LoRA under ``auto``: stays on Triton (no shuffle) and LoRA binds cleanly.
    - With expert LoRA under explicit ``aiter``: refuses cleanly at startup before shuffling.
    """
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    cfg = _tiny_thinker_config(
        moe_backend="auto",
        hidden_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
    )
    _write_moe_backend_table(
        tmp_path,
        shape={"E": 4, "N": 256, "K": 64, "top_k": 2},
        impl="aiter",
    )
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")

    shuffle_calls = []

    def fake_shuffle_weight(t: torch.Tensor, layout=(16, 16)) -> torch.Tensor:
        shuffle_calls.append(tuple(t.shape))
        out = t.clone()
        out.is_shuffled = True
        out.aiter_shuffle_layout = tuple(layout)
        out.aiter_shuffle_is_guinterleave = False
        return out

    # Attention-only LoRA does not target experts -> nodes_with_expert_lora stays empty.
    attn_spec = _build_expert_lora_spec(cfg, include_experts=False)
    assert nodes_with_expert_lora([attn_spec]) == frozenset()
    expert_spec = _build_expert_lora_spec(cfg, include_experts=True)
    expert_nodes = nodes_with_expert_lora([expert_spec])
    assert expert_nodes == frozenset({"Thinker"})

    _install_fake_aiter_shuffle(monkeypatch, fake_shuffle_weight)
    _patch_thinker_loader(monkeypatch, materialize_on_cpu=True)

    # EngineManager passes has_expert_lora only to models whose get_submodule accepts it.
    assert _accepts_kwarg(qom.Qwen3OmniModel.get_submodule, "has_expert_lora")
    assert not _accepts_kwarg(lambda self, node_name, device="cpu": None, "has_expert_lora")

    # Control: without expert LoRA, auto + table hit shuffles experts for AITER.
    fake_self = SimpleNamespace(config=cfg, local_dir="/nonexistent")
    loaded_no_lora = qom.Qwen3OmniModel._create_thinker_submodule(
        fake_self, "cuda:0", NodePrecision(torch.bfloat16), has_expert_lora=False,
    )
    assert all(layer.mlp.experts._aiter_moe for layer in loaded_no_lora.model.layers)
    assert len(shuffle_calls) == 2 * len(loaded_no_lora.model.layers)

    # With expert LoRA declared on Thinker, auto keeps experts on Triton and LoRA binds cleanly.
    pool = LoraAdapterPool(expert_spec, "cpu", rank=0, world_size=1, dtype=torch.bfloat16)

    shuffle_calls.clear()
    loaded_auto = qom.Qwen3OmniModel._create_thinker_submodule(
        fake_self, "cuda:0", NodePrecision(torch.bfloat16),
        has_expert_lora="Thinker" in expert_nodes,
    )
    assert not shuffle_calls
    assert all(not layer.mlp.experts._aiter_moe for layer in loaded_auto.model.layers)

    holder = torch.nn.Module()
    holder.model = loaded_auto
    bind_module_lora(holder, {expert_spec.resource_key: pool})
    for layer in loaded_auto.model.layers:
        assert not layer.mlp.experts._aiter_moe
        assert {"gate_up_proj", "down_proj"} <= set(layer.mlp.experts.lora_params)

    # Explicit aiter (via model_kwargs or ep_config) refuses expert LoRA cleanly before shuffling.
    shuffle_calls.clear()
    aiter_cfg = _tiny_thinker_config(
        moe_backend="aiter",
        hidden_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
    )
    with pytest.raises(ValueError, match="expert LoRA"):
        qom.Qwen3OmniModel._create_thinker_submodule(
            SimpleNamespace(config=aiter_cfg, local_dir="/nonexistent"),
            "cuda:0",
            NodePrecision(torch.bfloat16),
            has_expert_lora="Thinker" in expert_nodes,
        )
    with pytest.raises(ValueError, match="expert LoRA"):
        qom.Qwen3OmniModel._create_thinker_submodule(
            fake_self,
            "cuda:0",
            NodePrecision(torch.bfloat16),
            moe_parallel=MoeParallelConfig(moe_backend="aiter"),
            has_expert_lora="Thinker" in expert_nodes,
        )
    assert not shuffle_calls

    # EP / mask_padding under auto also stay on Triton even when a table entry matches.
    for ep_cfg in (MoeParallelConfig(parallel="ep"), MoeParallelConfig(mask_padding=True)):
        group = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1]) if ep_cfg.parallel == "ep" else None
        loaded_skip = qom.Qwen3OmniModel._create_thinker_submodule(
            fake_self, "cuda:0", NodePrecision(torch.bfloat16), tp_group=group, moe_parallel=ep_cfg,
        )
        assert all(not layer.mlp.experts._aiter_moe for layer in loaded_skip.model.layers)
    assert not shuffle_calls


def test_expert_lora_bind_refuses_aiter_shuffled_experts_at_startup(monkeypatch):
    """Binding expert LoRA onto already AITER-shuffled ``FusedExperts`` fails at startup
    (bind time) with a clear error naming ``moe_backend: triton`` instead of crashing mid-serving."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    cfg = _tiny_thinker_config()
    spec = _build_expert_lora_spec(cfg)
    pool = LoraAdapterPool(spec, "cpu", rank=0, world_size=1, dtype=torch.bfloat16)

    holder = torch.nn.Module()
    holder.model = Qwen3OmniThinkerModel(cfg)
    experts = holder.model.model.layers[0].mlp.experts
    experts._aiter_moe = True
    original_cls = type(experts)

    with pytest.raises(ValueError, match="AITER fused MoE.*moe_backend: triton"):
        bind_module_lora(holder, {spec.resource_key: pool})
    # Failed bind restores the unbound class.
    assert type(experts) is original_cls

    # Reverse order: if LoRA was already bound before process_weights_after_loading,
    # resolve_moe_backend keeps auto on Triton and refuses explicit aiter.
    triton_holder = torch.nn.Module()
    triton_holder.model = Qwen3OmniThinkerModel(_tiny_thinker_config(moe_backend="triton"))
    process_weights_after_loading(triton_holder.model, torch.device("cpu"))
    bind_module_lora(triton_holder, {spec.resource_key: pool})
    bound_block = triton_holder.model.model.layers[0].mlp
    assert {"gate_up_proj", "down_proj"} <= set(bound_block.experts.lora_params)
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")
    assert (
        resolve_moe_backend(
            backend="auto",
            dtype=torch.bfloat16,
            device=GPU,
            has_expert_lora=bool(bound_block.experts.lora_params),
            **THINKER,
        )
        == "triton"
    )
    with pytest.raises(ValueError, match="expert LoRA"):
        resolve_moe_backend(
            backend="aiter",
            dtype=torch.bfloat16,
            device=GPU,
            has_expert_lora=bool(bound_block.experts.lora_params),
            **THINKER,
        )


def test_validation_refuses_explicit_aiter_with_expert_lora_scoped_to_node():
    spec = _build_expert_lora_spec(_tiny_thinker_config())
    fake_model = SimpleNamespace(
        get_default_sharding_config=lambda: ShardingConfig(
            groups=[], tp_enabled_nodes={"Thinker", "Talker"}, shard_dim={}, ep_enabled_nodes={"Thinker"},
        ),
    )

    node_group = {"node_names": ["Thinker"], "ranks": [0], "ep_config": {"moe_backend": "aiter"}}
    (problem,) = _expert_lora_with_aiter_moe([spec], {"node_groups": [node_group]}, fake_model)
    assert "AITER fused MoE" in problem and "experts_gate_up_proj" in problem

    (model_problem,) = _expert_lora_with_aiter_moe(
        [spec],
        {"node_groups": [{"node_names": ["Thinker"], "ranks": [0]}], "model_kwargs": {"moe_backend": "aiter"}},
        fake_model,
    )
    assert "AITER fused MoE" in model_problem

    # Thinker-scoped model_kwargs.moe_backend='aiter' must NOT refuse expert LoRA on a non-Thinker node.
    talker_expert_spec = LoraSpec(
        resource_key="lora",
        nodes=frozenset({"Talker"}),
        targets={
            "experts_gate_up_proj": LoraTarget(
                in_features=64,
                out_slices=(16, 16),
                parallel="column",
                slice_names=("gate", "up"),
                experts=8,
                node="Talker",
            ),
        },
        num_layers=2,
    )
    assert not list(_expert_lora_with_aiter_moe(
        [talker_expert_spec],
        {
            "node_groups": [{"node_names": ["Thinker", "Talker"], "ranks": [0]}],
            "model_kwargs": {"moe_backend": "aiter"},
        },
        fake_model,
    ))

    # Triton or auto config passes static validation, including per-node triton override over model-level aiter.
    assert not list(_expert_lora_with_aiter_moe(
        [spec],
        {"node_groups": [{"node_names": ["Thinker"], "ranks": [0], "ep_config": {"moe_backend": "triton"}}]},
        fake_model,
    ))
    assert not list(_expert_lora_with_aiter_moe(
        [spec],
        {
            "node_groups": [{"node_names": ["Thinker"], "ranks": [0], "ep_config": {"moe_backend": "triton"}}],
            "model_kwargs": {"moe_backend": "aiter"},
        },
        fake_model,
    ))


# ---------------------------------------------------------------------------
# Discarded route_align & cast avoidance when AITER is active
# ---------------------------------------------------------------------------


def test_aiter_block_skips_route_align_and_requests_int32_ids(monkeypatch):
    block = ParallelSparseMoeBlock(
        hidden_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        router=TopKRouter(16, 4, 2, norm_topk_prob=True, fused_softmax_topk=True),
    )
    calls = []
    real_route = moe._route

    def record_route(gate, flat, align_w1, router_states, *, int32_ids=False):
        calls.append((align_w1, int32_ids))
        return real_route(gate, flat, align_w1, router_states, int32_ids=int32_ids)

    monkeypatch.setattr(moe, "_route", record_route)
    block.experts._dispatch = lambda flat, *args, **kwargs: torch.zeros_like(flat)

    x = torch.randn(3, 16)
    block(x)
    assert calls[-1][0] is block.experts.gate_up_proj
    assert calls[-1][1] is False

    block.experts._aiter_moe = True
    block(x)
    assert calls[-1] == (None, True)


def test_router_topk_fake_emits_int32_ids_when_requested():
    try:
        from mstar.utils.fused_moe import decode
    except ModuleNotFoundError:  # conftest's triton stand-in lacks triton.language.extra
        cuda_extra = types.ModuleType("triton.language.extra.cuda")
        cuda_extra.gdc_wait = cuda_extra.gdc_launch_dependents = None
        sys.modules["triton.language.extra"] = types.ModuleType("triton.language.extra")
        sys.modules["triton.language.extra.cuda"] = cuda_extra
        try:
            from mstar.utils.fused_moe import decode
        finally:
            del sys.modules["triton.language.extra"], sys.modules["triton.language.extra.cuda"]

    with FakeTensorMode():
        logits = torch.empty(5, 16, dtype=torch.bfloat16)
        w64, ids64 = decode.router_topk(logits, None, 4, 1.0, True, softmax=True)
        w32, ids32 = decode.router_topk(logits, None, 4, 1.0, True, softmax=True, int32_ids=True)
    assert (w64.dtype, ids64.dtype) == (torch.float32, torch.int64)
    assert (w32.dtype, ids32.dtype) == (torch.float32, torch.int32)
    assert w32.shape == ids32.shape == (5, 4)


# ---------------------------------------------------------------------------
# Shuffled-weight safety, atomic finalization, import check & fake op
# ---------------------------------------------------------------------------


def test_dispatch_and_weight_loaders_refuse_cpu_or_reload_when_aiter_shuffled():
    experts = FusedExperts(num_experts=4, hidden_size=16, intermediate_size=16, num_experts_per_tok=2)
    experts._aiter_moe = True
    x = torch.randn(2, 16)
    w = torch.full((2, 2), 0.5)
    ids = torch.zeros((2, 2), dtype=torch.int32)

    with pytest.raises(RuntimeError, match="shuffled for AITER"):
        experts(x, w, ids)
    with pytest.raises(RuntimeError, match="AITER-shuffled"):
        experts.gate_up_proj.weight_loader(experts.gate_up_proj, torch.zeros(16, 16), "gate:0")
    with pytest.raises(RuntimeError, match="AITER-shuffled"):
        experts.down_proj.weight_loader(experts.down_proj, torch.zeros(16, 16), "down:0")


def test_shuffle_aiter_weights_preserves_attributes_and_validates_upfront(monkeypatch):
    def fake_shuffle_weight(t: torch.Tensor, layout=(16, 16)) -> torch.Tensor:
        out = t.clone()
        out.is_shuffled = True
        out.aiter_shuffle_layout = tuple(layout)
        out.aiter_shuffle_is_guinterleave = False
        return out

    _install_fake_aiter_shuffle(monkeypatch, fake_shuffle_weight)

    experts = FusedExperts(num_experts=2, hidden_size=64, intermediate_size=128, num_experts_per_tok=1).to(
        torch.bfloat16,
    )
    shuffle_aiter_weights(experts.gate_up_proj, experts.down_proj)
    for param in (experts.gate_up_proj, experts.down_proj):
        assert getattr(param, "is_shuffled", False) is True
        assert getattr(param, "aiter_shuffle_layout", None) == (16, 16)
        assert getattr(param, "aiter_shuffle_is_guinterleave", None) is False

    # Upfront validation catches bad dtype and unaligned geometry before calling shuffle_weight.
    fp16_experts = FusedExperts(num_experts=2, hidden_size=64, intermediate_size=128, num_experts_per_tok=1).to(
        torch.float16,
    )
    with pytest.raises(ValueError, match="bfloat16"):
        shuffle_aiter_weights(fp16_experts.gate_up_proj, fp16_experts.down_proj)

    bad_hidden = FusedExperts(num_experts=2, hidden_size=48, intermediate_size=128, num_experts_per_tok=1).to(
        torch.bfloat16,
    )
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        shuffle_aiter_weights(bad_hidden.gate_up_proj, bad_hidden.down_proj)

    bad_inter = FusedExperts(num_experts=2, hidden_size=64, intermediate_size=96, num_experts_per_tok=1).to(
        torch.bfloat16,
    )
    with pytest.raises(ValueError, match="divisible by 128"):
        shuffle_aiter_weights(bad_inter.gate_up_proj, bad_inter.down_proj)


def test_shuffle_aiter_weights_is_atomic_when_second_shuffle_fails(monkeypatch):
    """A failure while shuffling ``down_proj`` must leave ``gate_up_proj`` untouched
    (original tensor, no shuffle attributes, and ``_aiter_moe`` still False)."""
    calls = 0

    def fail_on_second(t: torch.Tensor, layout=(16, 16)) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated second shuffle failure")
        out = t.clone().fill_(99.0)
        out.is_shuffled = True
        out.aiter_shuffle_layout = tuple(layout)
        out.aiter_shuffle_is_guinterleave = False
        return out

    _install_fake_aiter_shuffle(monkeypatch, fail_on_second)
    _on_rocm_gpu(monkeypatch, "AMD Instinct MI300X", "gfx942")

    experts = FusedExperts(
        num_experts=2, hidden_size=64, intermediate_size=128, num_experts_per_tok=1, moe_backend="aiter",
    ).to(torch.bfloat16)
    with torch.no_grad():
        experts.gate_up_proj.fill_(1.0)
        experts.down_proj.fill_(2.0)
    w1_ptr = experts.gate_up_proj.data_ptr()
    w2_ptr = experts.down_proj.data_ptr()
    w1_shape = experts.gate_up_proj.shape
    w2_shape = experts.down_proj.shape

    with pytest.raises(RuntimeError, match="simulated second shuffle failure"):
        experts.process_weights_after_loading(GPU)

    assert not experts._aiter_moe
    assert experts.gate_up_proj.data_ptr() == w1_ptr
    assert experts.down_proj.data_ptr() == w2_ptr
    assert torch.equal(experts.gate_up_proj.data, torch.ones(w1_shape, dtype=torch.bfloat16))
    assert torch.equal(experts.down_proj.data, torch.full(w2_shape, 2.0, dtype=torch.bfloat16))
    for param in (experts.gate_up_proj, experts.down_proj):
        for attr in aiter_moe._SHUFFLE_ATTRS:
            assert not hasattr(param, attr)


def test_have_aiter_returns_false_on_broken_import(monkeypatch):
    aiter_moe._have_aiter.cache_clear()
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "aiter" or name.startswith("aiter."):
            raise OSError("broken shared library")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    assert aiter_moe._have_aiter() is False


def test_aiter_fused_moe_fake_preserves_hidden_shape_and_dtype():
    with FakeTensorMode():
        x = torch.empty(7, 2048, dtype=torch.bfloat16)
        w1 = torch.empty(128, 1536, 2048, dtype=torch.bfloat16)
        w2 = torch.empty(128, 2048, 768, dtype=torch.bfloat16)
        tw = torch.empty(7, 8, dtype=torch.float32)
        ids = torch.empty(7, 8, dtype=torch.int32)
        out = aiter_fused_moe(x, w1, w2, tw, ids)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
