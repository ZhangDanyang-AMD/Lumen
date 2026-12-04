"""Versioned static per-shape dispatch for MXFP4 FlyDSL GEMM candidates.

The online autotuner measures candidates inside the training hot path, which is
both slow and fragile when the same ``(M, N, K)`` reappears with a different
operand layout.  This module implements the offline alternative:

* a persisted, versioned table maps a *complete* GEMM signature to one FlyDSL
  configuration that was measured to win on the **full op path** (prep + GEMM);
* the lookup is exact first, then retries with the AITER ``get_padded_m``
  bucket (fine level 0, then coarse level 1) while the kernel keeps receiving
  the real ``M`` and masks its own edge;
* every miss, illegal configuration, unknown operand layout, or table/version
  mismatch falls back to the plain Triton kernel *explicitly* -- this module
  never consults the autotuner and never lets Lumen's implicit default pick a
  different backend;
* each dispatch decision is appended to a per-rank JSONL audit log.

Enable with ``LUMEN_MXFP4_STATIC_DISPATCH=1``.  The table path defaults to
``mxfp4_static_dispatch_table.json`` next to this module and can be overridden
with ``LUMEN_MXFP4_STATIC_DISPATCH_TABLE``.  ``LUMEN_MXFP4_STATIC_DISPATCH_LOG_DIR``
turns on the audit log.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

__all__ = [
    "ENABLED",
    "TABLE_VERSION",
    "Decision",
    "get_padded_m",
    "lookup",
    "lookup_signature",
    "record",
    "state",
]

# Bump whenever the table schema or the signature fields change.  A table with a
# different value is rejected as a whole instead of partially misinterpreted.
TABLE_VERSION = "mxfp4-flydsl-static-v1"
SIGNATURE_SCHEMA = 1

_ENABLED = os.environ.get("LUMEN_MXFP4_STATIC_DISPATCH", "0") == "1"
_DEFAULT_TABLE = Path(__file__).with_name("mxfp4_static_dispatch_table.json")
_TABLE_PATH = os.environ.get("LUMEN_MXFP4_STATIC_DISPATCH_TABLE", "")
_LOG_DIR = os.environ.get("LUMEN_MXFP4_STATIC_DISPATCH_LOG_DIR", "")

# Audit counters are per process.  They are written out at exit so a rank's
# coverage can be reviewed even when the JSONL log is not enabled.
_COUNTERS: Dict[str, int] = {}
_COUNTERS_LOCK = threading.Lock()
_LOGGED_ONCE = set()


class Decision(NamedTuple):
    """Outcome of one static lookup."""

    config: Optional[str]
    kind: str  # "exact", "padded", "plain"
    reason: str
    matched_m: Optional[int]
    signature_key: str
    bucket_level: Optional[int]
    signature: Optional[Dict[str, Any]] = None


class _State:
    __slots__ = ("usable", "reason", "table", "impl_hash", "prerequisites")

    def __init__(self) -> None:
        self.usable = False
        self.reason = "not_loaded"
        self.table: Dict[str, Any] = {}
        self.impl_hash = "unavailable"
        self.prerequisites: Dict[str, Any] = {}


_STATE = _State()
_STATE_LOCK = threading.Lock()
_LOADED = False


def _warn_once(tag: str, message: str, *args) -> None:
    if tag in _LOGGED_ONCE:
        return
    _LOGGED_ONCE.add(tag)
    try:
        import logging

        logging.getLogger(__name__).warning(message, *args)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Runtime identities / table validation
# ---------------------------------------------------------------------------

_AITER_KEY_FILES = (
    "ops/triton/gemm/basic/gemm_afp4wfp4.py",
    "ops/triton/gemm/basic/gemm_afp4wfp4_preshuffle.py",
    "ops/gemm_op_a4w4.py",
    "tuned_gemm.py",
)


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _aiter_identity() -> Dict[str, str]:
    try:
        import aiter
    except Exception:
        return {"__aiter_import__": "unavailable"}
    root = Path(aiter.__file__).resolve().parent
    return {name: _sha256_file(root / name) for name in _AITER_KEY_FILES}


def _mxfp4_config_identity() -> str:
    try:
        from lumen.ops.quantize import flydsl_mxfp4
    except Exception:
        return "unavailable"
    payload = {
        "backend_names": list(flydsl_mxfp4.backend_names()),
        "configs": [
            flydsl_mxfp4.config_identity(config)
            for config in flydsl_mxfp4._CONFIGS
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def runtime_identities() -> Dict[str, Any]:
    """Identities that make a table only valid for one exact implementation."""
    import torch

    try:
        import lumen

        lumen_version = getattr(lumen, "__version__", "unknown")
    except Exception:
        lumen_version = "unavailable"
    try:
        from lumen.ops.quantize import flydsl_mxfp4
        from lumen.ops.quantize.ops import triton_arch

        arch = triton_arch()
        flydsl_version = flydsl_mxfp4.FLYDSL_RUNTIME_VERSION
    except Exception:
        arch = "unavailable"
        flydsl_version = "unavailable"
    return {
        "arch": arch,
        "torch": torch.__version__,
        "lumen_version": lumen_version,
        "flydsl_runtime": flydsl_version,
        "aiter": _aiter_identity(),
        "mxfp4_config_table": _mxfp4_config_identity(),
        "static_dispatch_module": _sha256_file(Path(__file__)),
        "lumen_linear_module": _sha256_file(Path(__file__).with_name("linear.py")),
        "block_size": 32,
    }


def _prerequisite_mismatch(
    table: Dict[str, Any], current: Dict[str, Any]
) -> Optional[str]:
    expected = table.get("prerequisites")
    if not isinstance(expected, dict):
        return "missing_prerequisites"
    for key, value in expected.items():
        if current.get(key) != value:
            return f"{key}"
    return None


def current_impl_hash() -> str:
    """Hash of the live runtime identities (also used by the offline builder)."""
    loaded = _load_state()
    if loaded.impl_hash != "unavailable":
        return loaded.impl_hash
    identities = runtime_identities()
    return hashlib.sha256(
        json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _load_state() -> _State:
    global _LOADED
    if _LOADED:
        return _STATE
    with _STATE_LOCK:
        if _LOADED:
            return _STATE
        _LOADED = True
        if not _ENABLED:
            _STATE.reason = "disabled"
            return _STATE
        path = Path(os.environ.get("LUMEN_MXFP4_STATIC_DISPATCH_TABLE", "") or _DEFAULT_TABLE)
        try:
            raw = path.read_text()
            table = json.loads(raw)
        except FileNotFoundError:
            _STATE.reason = f"table_missing:{path}"
            _warn_once("missing", "MXFP4 static dispatch: table missing at %s; plain Triton only", path)
            return _STATE
        except Exception as exc:  # malformed JSON must not poison training
            _STATE.reason = f"table_unreadable:{type(exc).__name__}"
            _warn_once("unreadable", "MXFP4 static dispatch: cannot read %s (%s); plain Triton only", path, exc)
            return _STATE
        if not isinstance(table, dict):
            _STATE.reason = "table_not_object"
            return _STATE
        if table.get("schema") != SIGNATURE_SCHEMA:
            _STATE.reason = f"schema_mismatch:{table.get('schema')}"
            _warn_once("schema", "MXFP4 static dispatch: schema %s != %s; plain Triton only", table.get("schema"), SIGNATURE_SCHEMA)
            return _STATE
        if table.get("table_version") != TABLE_VERSION:
            _STATE.reason = f"table_version_mismatch:{table.get('table_version')}"
            _warn_once("version", "MXFP4 static dispatch: table version %s != %s; plain Triton only", table.get("table_version"), TABLE_VERSION)
            return _STATE
        current = runtime_identities()
        mismatch = _prerequisite_mismatch(table, current)
        if mismatch is not None:
            _STATE.reason = f"prerequisite_mismatch:{mismatch}"
            _warn_once("prereq", "MXFP4 static dispatch: %s changed; plain Triton only", mismatch)
            return _STATE
        # Fail closed if FlyDSL itself cannot run here: a table entry that cannot
        # execute is still a fallback, but the state has to say why.
        try:
            from lumen.ops.quantize import flydsl_mxfp4

            if not flydsl_mxfp4.available():
                _STATE.reason = "flydsl_unavailable"
                _warn_once("flydsl", "MXFP4 static dispatch: FlyDSL backend unavailable; plain Triton only")
                return _STATE
        except Exception as exc:
            _STATE.reason = f"flydsl_probe_failed:{type(exc).__name__}"
            return _STATE
        _STATE.table = table
        _STATE.prerequisites = table.get("prerequisites", {})
        _STATE.impl_hash = hashlib.sha256(
            json.dumps(current, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        _STATE.usable = True
        _STATE.reason = "ok"
        return _STATE


def state() -> Dict[str, Any]:
    """Describe the loaded table for tests, logs and verification scripts."""
    loaded = _load_state()
    table = loaded.table if loaded.usable else {}
    return {
        "enabled": _ENABLED,
        "usable": loaded.usable,
        "reason": loaded.reason,
        "table_version": table.get("table_version"),
        "exact_entries": len(table.get("exact", {})),
        "bucketed_entries": len(table.get("bucketed", {})),
        "impl_hash": loaded.impl_hash,
        "prerequisites": loaded.prerequisites,
    }


def reset_state_for_tests() -> None:
    """Re-read the environment/table (tests only; not used by training)."""
    global _LOADED
    with _STATE_LOCK:
        _LOADED = False
        _STATE.usable = False
        _STATE.table = {}
        _STATE.reason = "not_loaded"
        _STATE.impl_hash = "unavailable"
        _STATE.prerequisites = {}
    _COUNTERS.clear()
    _LOGGED_ONCE.clear()


# ---------------------------------------------------------------------------
# Padded-M bucket helper (AITER semantics; pure-Python fallback)
# ---------------------------------------------------------------------------


def _fallback_padded_m(m: int, n: int, k: int, level: int) -> int:
    if level == 0:
        multiple = 16 if m <= 256 else 32 if m <= 1024 else 64 if m <= 4096 else 128
        return ((m + multiple - 1) // multiple) * multiple
    if level == 1:
        if m > 8192 and n > 4096:
            return 8192
        return 1 if m <= 1 else 1 << (m - 1).bit_length()
    raise ValueError(f"unsupported MXFP4 padded-M level: {level}")


@functools.lru_cache(maxsize=4096)
def _aiter_padded_m_fn():
    try:
        from aiter.ops.gemm_op_common import get_padded_m

        return get_padded_m
    except Exception:
        return None


@functools.lru_cache(maxsize=8192)
def get_padded_m(m: int, n: int, k: int, level: int = 0) -> int:
    """Return AITER's padded M for config bucketing (real M stays untouched)."""
    fn = _aiter_padded_m_fn()
    if fn is not None:
        try:
            return int(fn(m, n, k, level))
        except Exception:
            pass
    return _fallback_padded_m(m, n, k, level)


# ---------------------------------------------------------------------------
# Signature
# ---------------------------------------------------------------------------

_PHASES = {"fwd", "dgrad", "wgrad"}
_OP_ALIASES = {
    "qkv.weight": "qkv",
    "qkv": "qkv",
    "gate_up.weight": "gate_up",
    "gate_up": "gate_up",
    "down_proj.weight": "down_proj",
    "down_proj": "down_proj",
    "o_proj.weight": "o_proj",
    "o_proj": "o_proj",
}


def normalize_op_class(op_class: Optional[str]) -> str:
    if not op_class:
        return "unknown"
    text = str(op_class)
    if text in _OP_ALIASES:
        return _OP_ALIASES[text]
    if text.endswith(".weight"):
        text = text[: -len(".weight")]
    return text


def _tensor_layout(tensor) -> Dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
    }


def _scale_layout(scale, swizzled: bool) -> Dict[str, Any]:
    return {
        "shape": list(scale.shape),
        "stride": list(scale.stride()),
        "dtype": str(scale.dtype),
        "dim": scale.dim(),
        "swizzled": bool(swizzled),
    }


def build_signature(
    phase: Optional[str],
    op_class: Optional[str],
    a_fp4,
    w_fp4,
    scale_a,
    scale_w,
    *,
    layout_flags: Optional[Dict[str, bool]] = None,
    block_size: int = 32,
    impl_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Canonical signature for one MXFP4 GEMM dispatch.

    ``(M, N, K)`` alone is not enough: the same shape is dispatched with
    different operand layouts (row-major weight, transposed packed weight,
    transposed activation pair) and those layouts have different legal
    configurations.  Strides and scale shapes make the layout explicit.
    """
    flags = layout_flags or {}
    accepted_impl = impl_hash if impl_hash is not None else _load_state().impl_hash
    signature = {
        "signature_schema": SIGNATURE_SCHEMA,
        "impl": accepted_impl,
        "phase": phase if phase in _PHASES else "unknown",
        "op_class": normalize_op_class(op_class),
        "shape": {
            "m": int(a_fp4.shape[0]),
            "n": int(w_fp4.shape[0]),
            "k": int(a_fp4.shape[1] * 2),
        },
        "a": {
            **_tensor_layout(a_fp4),
            "shuffled": bool(flags.get("a_shuffled", False)),
        },
        "b": {
            **_tensor_layout(w_fp4),
            "shuffled": bool(flags.get("b_shuffled", False)),
        },
        "scale_a": _scale_layout(scale_a, flags.get("scale_a_swizzled", False)),
        "scale_b": _scale_layout(scale_w, flags.get("scale_b_swizzled", False)),
        "quant": {"block_size": int(block_size), "packed": "fp4x2", "scale": "e8m0"},
    }
    return signature


def bucket_signature(signature: Dict[str, Any], padded_m: int) -> Dict[str, Any]:
    """Signature used for bucketed lookup.

    Only ``M`` may differ between a real dispatch and the bucket key, but M
    appears in several tensor shapes (packed A rows, row-scale rows).  Replace
    every M-derived dimension so one measured bucket entry can serve a range of
    real M values; strides of contiguous row-major tensors do not depend on the
    row count and are kept as-is.
    """
    import copy

    bucket = copy.deepcopy(signature)
    real_m = int(bucket["shape"]["m"])
    bucket["shape"]["m"] = int(padded_m)
    if bucket["a"].get("shape"):
        bucket["a"]["shape"][0] = int(padded_m)
    scale_shape = bucket["scale_a"].get("shape") or []
    if scale_shape:
        if scale_shape[0] == real_m:
            bucket["scale_a"]["shape"][0] = int(padded_m)
        elif real_m > 0 and real_m % 32 == 0 and scale_shape[0] == real_m // 32:
            bucket["scale_a"]["shape"][0] = int(padded_m) // 32
    # A transposed/contiguous A may carry the row count in its stride; keep the
    # signature honest if that is how the operand was built.
    a_stride = bucket["a"].get("stride") or []
    bucket["a"]["stride"] = [int(padded_m) if value == real_m else value for value in a_stride]
    return bucket


def canonical_key(signature: Dict[str, Any]) -> str:
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def _config_legal(config_name: str, m: int, n: int, k: int) -> bool:
    try:
        from lumen.ops.quantize import flydsl_mxfp4
    except Exception:
        return False
    try:
        from lumen.ops.quantize.flydsl_mxfp4 import get_config, supported_configs

        get_config(config_name)  # unknown names must fail closed
        return config_name in {config.name for config in supported_configs(m, n, k)}
    except Exception:
        return False


def _entry_matches(entry: Dict[str, Any], m: int) -> bool:
    low = entry.get("m_min")
    high = entry.get("m_max")
    if low is None and high is None:
        return True
    if low is not None and m < int(low):
        return False
    if high is not None and m > int(high):
        return False
    return True


def lookup_signature(signature: Dict[str, Any]) -> Decision:
    """Resolve a precomputed signature (offline coverage checks, tests)."""
    loaded = _load_state()
    key = canonical_key(signature)
    if not loaded.usable:
        return Decision(None, "plain", loaded.reason, None, key, None, signature)
    m = signature["shape"]["m"]
    n = signature["shape"]["n"]
    k = signature["shape"]["k"]

    entry = loaded.table.get("exact", {}).get(key)
    if isinstance(entry, dict):
        config = entry.get("config")
        if isinstance(config, str) and _config_legal(config, m, n, k):
            return Decision(config, "exact", "ok", m, key, None, signature)
        return Decision(None, "plain", "exact_entry_illegal", None, key, None, signature)

    for level in (0, 1):
        try:
            padded = get_padded_m(m, n, k, level)
        except Exception:
            continue
        if padded == m:
            continue
        bucketed = bucket_signature(signature, padded)
        bucket_key = canonical_key(bucketed)
        bucket = loaded.table.get("bucketed", {}).get(bucket_key)
        if not isinstance(bucket, dict):
            continue
        if not _entry_matches(bucket, m):
            continue
        config = bucket.get("config")
        if isinstance(config, str) and _config_legal(config, m, n, k):
            return Decision(config, "padded", "ok", padded, bucket_key, level, bucketed)
    return Decision(None, "plain", "no_table_entry", None, key, None, signature)


def lookup(
    phase: Optional[str],
    op_class: Optional[str],
    a_fp4,
    w_fp4,
    scale_a,
    scale_w,
    *,
    layout_flags: Optional[Dict[str, bool]] = None,
    block_size: int = 32,
) -> Decision:
    """Resolve one dispatch to a table entry or an explicit plain fallback."""
    signature = build_signature(
        phase,
        op_class,
        a_fp4,
        w_fp4,
        scale_a,
        scale_w,
        layout_flags=layout_flags,
        block_size=block_size,
    )
    return lookup_signature(signature)


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------


def _rank() -> str:
    for name in ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
        value = os.environ.get(name)
        if value is not None:
            return value
    return "unknown"


def _bump(kind: str, reason: str) -> None:
    with _COUNTERS_LOCK:
        _COUNTERS[f"kind:{kind}"] = _COUNTERS.get(f"kind:{kind}", 0) + 1
        if reason != "ok":
            _COUNTERS[f"reason:{reason}"] = _COUNTERS.get(f"reason:{reason}", 0) + 1


def record(
    decision: Decision,
    phase: Optional[str],
    op_class: Optional[str],
    a_fp4,
    w_fp4,
) -> None:
    """Append one dispatch audit line (per rank/PID) and bump counters."""
    _bump(decision.kind, decision.reason)
    if not _LOG_DIR:
        return
    include_signature = (
        os.environ.get("LUMEN_MXFP4_STATIC_DISPATCH_LOG_SIGNATURE", "0") == "1"
    )
    try:
        directory = Path(_LOG_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"static-dispatch-rank{_rank()}-pid{os.getpid()}.jsonl"
        line = json.dumps(
            {
                "rank": _rank(),
                "pid": os.getpid(),
                "phase": phase,
                "op_class": normalize_op_class(op_class),
                "M": int(a_fp4.shape[0]),
                "N": int(w_fp4.shape[0]),
                "K": int(a_fp4.shape[1] * 2),
                "kind": decision.kind,
                "config": decision.config,
                "reason": decision.reason,
                "matched_m": decision.matched_m,
                "bucket_level": decision.bucket_level,
                "table_version": _STATE.table.get("table_version"),
                **({"signature": decision.signature} if include_signature else {}),
            },
            separators=(",", ":"),
        )
        with open(path, "a") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def counters() -> Dict[str, int]:
    with _COUNTERS_LOCK:
        return dict(_COUNTERS)


def _write_summary_at_exit() -> None:
    if not _LOG_DIR or not _ENABLED:
        return
    try:
        directory = Path(_LOG_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"static-dispatch-summary-rank{_rank()}-pid{os.getpid()}.json"
        payload = {
            "rank": _rank(),
            "pid": os.getpid(),
            "state": state(),
            "counters": counters(),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    except Exception:
        pass


import atexit as _atexit

_atexit.register(_write_summary_at_exit)

ENABLED = _ENABLED
