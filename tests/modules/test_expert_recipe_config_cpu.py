"""CPU checks that LumenConfig wires expert_recipe onto SonicMoE adapters."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402


def _import_targets():
    """Import config + sonic_moe without requiring a GPU-backed lumen package init."""
    try:
        from lumen.config import LumenConfig
        from lumen.modules.sonic_moe import SonicMoEExperts, replace_megatron_moe_experts

        return LumenConfig, SonicMoEExperts, replace_megatron_moe_experts
    except Exception:
        pass

    def owned(name):
        return name == "lumen" or name.startswith(("lumen.", "aiter", "megatron"))

    saved = {name: module for name, module in sys.modules.items() if owned(name)}
    for name in list(saved):
        del sys.modules[name]
    root = Path(__file__).resolve().parents[2] / "lumen"

    megatron = types.ModuleType("megatron")
    megatron_core = types.ModuleType("megatron.core")
    mapping = types.ModuleType("megatron.core.dist_checkpointing.mapping")
    mapping.ShardedTensor = object
    mapping.ShardedTensorFactory = object
    utils = types.ModuleType("megatron.core.utils")
    utils.get_pg_rank = lambda group: 0
    dist_ckpt = types.ModuleType("megatron.core.dist_checkpointing")
    for name, mod in (
        ("megatron", megatron),
        ("megatron.core", megatron_core),
        ("megatron.core.dist_checkpointing", dist_ckpt),
        ("megatron.core.dist_checkpointing.mapping", mapping),
        ("megatron.core.utils", utils),
    ):
        mod.__path__ = []
        sys.modules[name] = mod

    for name, path in (
        ("lumen", root),
        ("lumen.utils", root / "utils"),
        ("lumen.modules", root / "modules"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    handoff = types.ModuleType("lumen.utils.sonic_moe_handoff")
    handoff.consume_mapped_handoff = lambda *a, **k: None
    sys.modules["lumen.utils.sonic_moe_handoff"] = handoff

    try:
        import importlib.util

        cfg_spec = importlib.util.spec_from_file_location(
            "lumen.config", root / "config.py"
        )
        cfg_mod = importlib.util.module_from_spec(cfg_spec)
        sys.modules["lumen.config"] = cfg_mod
        cfg_spec.loader.exec_module(cfg_mod)

        sonic_spec = importlib.util.spec_from_file_location(
            "lumen.modules.sonic_moe", root / "modules" / "sonic_moe.py"
        )
        sonic_mod = importlib.util.module_from_spec(sonic_spec)
        sys.modules["lumen.modules.sonic_moe"] = sonic_mod
        sonic_spec.loader.exec_module(sonic_mod)

        result = (
            cfg_mod.LumenConfig,
            sonic_mod.SonicMoEExperts,
            sonic_mod.replace_megatron_moe_experts,
        )
    finally:
        for name in [m for m in sys.modules if owned(m)]:
            del sys.modules[name]
        sys.modules.update(saved)
    return result


LumenConfig, SonicMoEExperts, replace_megatron_moe_experts = _import_targets()


class MoELayer(nn.Module):
    """Name-matched stand-in for Megatron's MoELayer."""

    def __init__(self):
        super().__init__()
        src = nn.Module()
        src.config = SimpleNamespace(
            gated_linear_unit=True, add_bias_linear=False, expert_tensor_parallel_size=1
        )
        src.num_local_experts = 1
        src.ep_group = None
        expert = nn.Module()
        expert.linear_fc1 = nn.Linear(4, 8, bias=False)
        expert.linear_fc2 = nn.Linear(4, 4, bias=False)
        src.local_experts = nn.ModuleList([expert])
        self.experts = src


def test_replace_applies_precision_recipe():
    model = nn.Sequential(MoELayer())
    with mock.patch.dict("os.environ", {"LUMEN_MORI_PRESYNC_PACK": "0"}, clear=False):
        n = replace_megatron_moe_experts(model, precision_recipe="a4w4")
    assert n == 1
    assert isinstance(model[0].experts, SonicMoEExperts)
    assert model[0].experts.precision_recipe == "a4w4"


def test_replace_updates_existing_adapter_recipe():
    model = nn.Sequential(MoELayer())
    with mock.patch.dict("os.environ", {"LUMEN_MORI_PRESYNC_PACK": "0"}, clear=False):
        replace_megatron_moe_experts(model, precision_recipe="bf16")
        n = replace_megatron_moe_experts(model, precision_recipe="w4a16")
    assert n == 1
    assert model[0].experts.precision_recipe == "w4a16"


def test_patch_sonic_moe_writes_config_recipe():
    cfg = LumenConfig(sonic_moe=True, expert_recipe="a8w4")
    model = nn.Sequential(MoELayer())
    # quant_config is a read-only property, so it has to be patched on the class.
    with mock.patch.object(
        type(cfg), "quant_config", new_callable=mock.PropertyMock
    ) as quant_config:
        quant_config.return_value = SimpleNamespace(is_quantized=False)
        with mock.patch.dict("os.environ", {"LUMEN_MORI_PRESYNC_PACK": "0"}, clear=False):
            cfg._patch_sonic_moe(model)
    assert model[0].experts.precision_recipe == "a8w4"


def test_post_init_rejects_invalid_pairs():
    with pytest.raises(ValueError, match="requires sonic_moe=True"):
        LumenConfig(expert_recipe="a4w4")
    with pytest.raises(ValueError, match="not one of"):
        LumenConfig(attn_linear_recipe="fp8")


@pytest.mark.parametrize(
    "kwargs,bf16_half",
    [
        ({"attn_linear_recipe": "a4w4"}, "experts"),
        ({"sonic_moe": True, "expert_recipe": "a4w4"}, "attention"),
    ],
)
def test_post_init_warns_when_only_one_half_is_quantized(caplog, kwargs, bf16_half):
    with caplog.at_level(logging.INFO, logger="lumen.config"):
        LumenConfig(**kwargs)
    assert f"{bf16_half} stay BF16" in caplog.text


def test_post_init_is_quiet_when_both_halves_agree(caplog):
    with caplog.at_level(logging.INFO, logger="lumen.config"):
        LumenConfig(sonic_moe=True, expert_recipe="a4w4", attn_linear_recipe="a4w4")
        LumenConfig()
    assert "stay BF16" not in caplog.text
