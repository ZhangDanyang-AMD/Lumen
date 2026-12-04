"""Unit tests for the versioned MXFP4 static dispatch table.

The training-path behaviour (exact/padded/plain decisions and the RL KL gate) is
validated by ``examples/mxfp4/static_dispatch/verify_static_dispatch_table.py``
and the 5-step run; these tests pin the pure signature/table semantics.

Run with the GPU container environment (FlyDSL availability is part of the
runtime identity used by the table):

    LUMEN_MXFP4_FLYDSL=1 LUMEN_MXFP4_AUTOTUNE=0 LUMEN_MXFP4_STATIC_DISPATCH=1 \
    pytest tests/ops/test_mxfp4_static_dispatch.py -q
"""

import json
import os

import pytest

from lumen.ops.quantize import mxfp4_static_dispatch as sd


def _signature(m=1280, phase="dgrad", op_class="qkv", impl="impl-test"):
    return {
        "signature_schema": sd.SIGNATURE_SCHEMA,
        "impl": impl,
        "phase": phase,
        "op_class": op_class,
        "shape": {"m": m, "n": 4096, "k": 6144},
        "a": {
            "shape": [m, 3072],
            "stride": [3072, 1],
            "dtype": "torch.uint8",
            "shuffled": False,
        },
        "b": {
            "shape": [4096, 3072],
            "stride": [3072, 1],
            "dtype": "torch.uint8",
            "shuffled": False,
        },
        "scale_a": {
            "shape": [m, 192],
            "stride": [192, 1],
            "dtype": "torch.uint8",
            "dim": 2,
            "swizzled": False,
        },
        "scale_b": {
            "shape": [128, 192],
            "stride": [192, 1],
            "dtype": "torch.uint8",
            "dim": 2,
            "swizzled": False,
        },
        "quant": {"block_size": 32, "packed": "fp4x2", "scale": "e8m0"},
    }


def _table(path, payload):
    path.write_text(json.dumps(payload))
    os.environ["LUMEN_MXFP4_STATIC_DISPATCH_TABLE"] = str(path)
    sd.reset_state_for_tests()


@pytest.fixture
def clean_state(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMEN_MXFP4_STATIC_DISPATCH", "1")
    if not sd.ENABLED:
        pytest.skip("static dispatch env not set for the test process")
    yield
    sd.reset_state_for_tests()


def test_canonical_key_distinguishes_layout_and_phase():
    base = _signature()
    assert sd.canonical_key(base) == sd.canonical_key(_signature())

    different_phase = _signature(phase="wgrad")
    assert sd.canonical_key(base) != sd.canonical_key(different_phase)

    different_stride = _signature()
    different_stride["a"]["stride"] = [3072, 2]
    assert sd.canonical_key(base) != sd.canonical_key(different_stride)

    different_scale = _signature()
    different_scale["scale_b"]["swizzled"] = True
    assert sd.canonical_key(base) != sd.canonical_key(different_scale)


def test_bucket_signature_replaces_m_dependent_dimensions():
    signature = _signature(m=1277)
    bucket = sd.bucket_signature(signature, 1280)
    assert bucket["shape"]["m"] == 1280
    assert bucket["a"]["shape"][0] == 1280
    assert bucket["scale_a"]["shape"][0] == 1280
    # B and its scale have no M dimension.
    assert bucket["b"]["shape"] == signature["b"]["shape"]
    assert bucket["scale_b"]["shape"] == signature["scale_b"]["shape"]
    assert sd.canonical_key(bucket) != sd.canonical_key(signature)


def test_get_padded_m_levels():
    assert sd.get_padded_m(1277, 4096, 4096, 0) == 1280
    assert sd.get_padded_m(1277, 4096, 4096, 1) == 2048
    assert sd.get_padded_m(1280, 4096, 4096, 0) == 1280
    assert sd.get_padded_m(1120, 4096, 4096, 0) == 1152


def test_prerequisite_mismatch_reports_field():
    current = {"arch": "gfx950", "flydsl_runtime": "0.3.4.1"}
    table = {"prerequisites": {"arch": "gfx950", "flydsl_runtime": "0.3.4.1"}}
    assert sd._prerequisite_mismatch(table, current) is None
    current_bad = dict(current, flydsl_runtime="0.2.0")
    assert sd._prerequisite_mismatch(table, current_bad) == "flydsl_runtime"


def test_table_version_mismatch_falls_back_to_plain(clean_state, tmp_path):
    payload = {
        "schema": sd.SIGNATURE_SCHEMA,
        "table_version": "wrong-version",
        "prerequisites": {},
        "exact": {},
        "bucketed": {},
    }
    _table(tmp_path / "table.json", payload)
    state = sd.state()
    assert not state["usable"]
    assert "table_version_mismatch" in state["reason"]
    decision = sd.lookup_signature(_signature())
    assert decision.kind == "plain"
    assert decision.config is None


def test_exact_hit_and_illegal_config_falls_back(clean_state, tmp_path):
    from lumen.ops.quantize import flydsl_mxfp4

    signature = _signature()
    signature["impl"] = sd.current_impl_hash()
    legal = tuple(flydsl_mxfp4.supported_configs(1280, 4096, 6144))
    if not legal:
        pytest.skip("no legal FlyDSL configuration in this environment")
    payload = {
        "schema": sd.SIGNATURE_SCHEMA,
        "table_version": sd.TABLE_VERSION,
        "prerequisites": sd.runtime_identities(),
        "exact": {
            sd.canonical_key(signature): {
                "signature": signature,
                "config": legal[0].name,
                "evidence": {"source": "unit-test"},
            }
        },
        "bucketed": {},
    }
    _table(tmp_path / "table.json", payload)
    decision = sd.lookup_signature(signature)
    assert decision.kind == "exact"
    assert decision.config == legal[0].name

    broken = json.loads(json.dumps(payload))
    broken["exact"][sd.canonical_key(signature)]["config"] = "flydsl_not_a_real_config"
    _table(tmp_path / "broken.json", broken)
    decision = sd.lookup_signature(signature)
    assert decision.kind == "plain"
    assert decision.reason == "exact_entry_illegal"


def test_bucket_hit_requires_measured_m_range(clean_state, tmp_path):
    from lumen.ops.quantize import flydsl_mxfp4

    real_m = 1277
    padded = sd.get_padded_m(real_m, 4096, 6144, 0)
    if padded == real_m:
        pytest.skip("shape already aligned to its bucket")
    signature = _signature(m=real_m)
    signature["impl"] = sd.current_impl_hash()
    legal = tuple(flydsl_mxfp4.supported_configs(real_m, 4096, 6144))
    if not legal:
        pytest.skip("no legal FlyDSL configuration in this environment")
    bucket_key = sd.canonical_key(sd.bucket_signature(signature, padded))
    payload = {
        "schema": sd.SIGNATURE_SCHEMA,
        "table_version": sd.TABLE_VERSION,
        "prerequisites": sd.runtime_identities(),
        "exact": {},
        "bucketed": {
            bucket_key: {
                "signature": sd.bucket_signature(signature, padded),
                "config": legal[0].name,
                "bucket_level": 0,
                "m_min": 1200,
                "m_max": 1344,
                "evidence": {"source": "unit-test"},
            }
        },
    }
    _table(tmp_path / "table.json", payload)
    decision = sd.lookup_signature(signature)
    assert decision.kind == "padded"
    assert decision.config == legal[0].name
    assert decision.matched_m == padded

    outside = _signature(m=1400)
    outside["impl"] = sd.current_impl_hash()
    decision = sd.lookup_signature(outside)
    assert decision.kind == "plain"
