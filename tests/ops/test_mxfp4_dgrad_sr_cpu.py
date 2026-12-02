"""Dgrad stochastic-rounding stream and Sonic dispatch wiring, without GPU kernels."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2] / "lumen"


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sr():
    return _load("test_mxfp4_dgrad_sr_module", "utils/mxfp4_dgrad_sr.py")


@pytest.fixture
def op(monkeypatch):
    dispatch = ModuleType("lumen.ops.dispatch")
    dispatch.Backend = type("Backend", (), {"TRITON": "triton", "GLUON": "gluon"})
    for name in (
        "pack_pre_routed_weights",
        "pre_routed_w4a16",
        "pre_routed_a4w4",
        "pre_routed_a4w4_bf16_main_grad",
        "pre_routed_a4w4_wgrad",
        "pre_routed_a4w4_wgrad_gluon",
        "pre_routed_a8w4",
        "pre_routed_a8w4f",
        "pre_routed_mapped",
    ):
        setattr(dispatch, "_probe_aiter_" + name, lambda: None)
    dispatch.try_backends = lambda backends, *args, **kwargs: backends[0][1](
        *args, **{k: v for k, v in kwargs.items() if k != "op_name"}
    )
    monkeypatch.setitem(sys.modules, "lumen.ops.dispatch", dispatch)
    return _load("test_mxfp4_dgrad_sr_sonic", "ops/moe/mxfp4_sonic.py")


def _fake_aiter(monkeypatch, version):
    names = ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.moe")
    modules = [ModuleType(n) for n in names]
    for parent, child in zip(modules, modules[1:]):
        setattr(parent, child.__name__.rsplit(".", 1)[1], child)
    sonic = ModuleType("aiter.ops.triton.moe.sonic_mxfp4")
    if version is not None:
        sonic.DGRAD_SR_API_VERSION = version
    modules[-1].sonic_mxfp4 = sonic
    for module in (*modules, sonic):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def test_seed_is_deterministic_and_distinct_per_rank_and_run(sr):
    seeds = {sr.derive_seed(run, rank) for run in (1234, 1235) for rank in range(8)}
    assert len(seeds) == 16
    assert sr.derive_seed(1234, 3) == sr.derive_seed(1234, 3)
    assert all(0 <= s < 1 << 63 for s in seeds)


def test_stream_hands_out_disjoint_increasing_ranges(sr):
    lines = []
    stream = sr.DgradSRStream(1234, 2, log=lambda *a, **k: lines.append(a[0]))
    ranges = [stream(c) for c in (100, 7, 100, 5000)]
    assert {seed for seed, _ in ranges} == {sr.derive_seed(1234, 2)}
    assert [offset for _, offset in ranges] == [0, 100, 107, 207]
    assert stream.offset == 5207 and stream.calls == 4
    # Logged on calls 1, 2 and 4 only.
    assert len(lines) == 3 and "call=4" in lines[-1]
    with pytest.raises(ValueError):
        stream(0)


def test_switch_defaults_off_and_rejects_garbage(sr, monkeypatch):
    monkeypatch.delenv(sr.ENV, raising=False)
    assert sr.stream() is None
    monkeypatch.setenv(sr.ENV, "yes")
    with pytest.raises(ValueError):
        sr.enabled()


def test_stream_is_a_process_singleton_seeded_from_env(sr, monkeypatch):
    monkeypatch.setenv(sr.ENV, "1")
    monkeypatch.setenv(sr.SEED_ENV, "0x2a")
    sr.reset()
    try:
        first = sr.stream()
        assert first is sr.stream()
        assert first.run_seed == 42 and first.rank == 0
    finally:
        sr.reset()


def test_dispatch_omits_dgrad_sr_when_off(op, monkeypatch):
    calls = []
    monkeypatch.setattr(
        op,
        "_probe_aiter_pre_routed_a4w4_bf16_main_grad",
        lambda: lambda *a, **k: calls.append(k) or "ok",
    )
    assert op.pre_routed_a4w4(1, 2, 3, 4, 5, 6, main_grads=("g1", "g2")) == "ok"
    assert calls == [{"main_grads": ("g1", "g2")}]


def test_dispatch_forwards_dgrad_sr_on_main_grad_path(op, monkeypatch):
    _fake_aiter(monkeypatch, 1)
    calls = []
    monkeypatch.setattr(
        op,
        "_probe_aiter_pre_routed_a4w4_bf16_main_grad",
        lambda: lambda *a, **k: calls.append(k) or "ok",
    )
    reserve = object()
    op.pre_routed_quantized(
        "a4w4", 1, 2, 3, 4, 5, 6, main_grads=("g1", "g2"), dgrad_sr=reserve
    )
    assert calls == [{"main_grads": ("g1", "g2"), "dgrad_sr": reserve}]


def test_dispatch_requires_aiter_dgrad_sr_api(op, monkeypatch):
    _fake_aiter(monkeypatch, None)
    with pytest.raises(RuntimeError, match="DGRAD_SR_API_VERSION"):
        op.pre_routed_a4w4(1, 2, 3, 4, 5, 6, main_grads=("g1", "g2"), dgrad_sr=object())


def test_dgrad_sr_is_rejected_for_other_recipes(op):
    with pytest.raises(ValueError, match="a4w4"):
        op.pre_routed_quantized("a8w4", 1, 2, 3, 4, 5, dgrad_sr=object())
