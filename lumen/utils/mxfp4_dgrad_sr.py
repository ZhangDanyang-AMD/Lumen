# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0
"""Philox counter stream for stochastic rounding of Sonic MXFP4 dgrad operands.

``LUMEN_MXFP4_DGRAD_SR=1`` makes the a4w4 Sonic experts round their dgrad
operands (FC2 dY and FC1 dH) stochastically. Each rank owns one stream: its
seed is derived from the run seed and the global rank, and its counter offset
only moves forward, so every quantization in a process (layer, microbatch and
step) draws a disjoint counter range. The offset restarts at zero in a new
process, so a resumed run replays the draws of its first steps on new data.
"""

import hashlib
import os
import struct
import threading

ENV = "LUMEN_MXFP4_DGRAD_SR"
SEED_ENV = "LUMEN_MXFP4_DGRAD_SR_SEED"
SCHEMA = b"lumen.mxfp4_dgrad_sr.v1"
_COUNTER_LIMIT = (1 << 63) - 1


def enabled():
    value = os.environ.get(ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def derive_seed(run_seed, rank):
    """63-bit Philox seed for one rank; distinct ranks get unrelated seeds."""
    if type(run_seed) is not int or not 0 <= run_seed < 1 << 64:
        raise ValueError("run_seed must be a u64")
    if type(rank) is not int or not 0 <= rank < 1 << 32:
        raise ValueError("rank must be a u32")
    digest = hashlib.sha256(SCHEMA + b"\0" + struct.pack("<QI", run_seed, rank)).digest()
    return int.from_bytes(digest[:8], "little") & _COUNTER_LIMIT


class DgradSRStream:
    """``reserve(counters) -> (seed, offset)`` over one rank's counter space."""

    def __init__(self, run_seed, rank, log=print):
        self.run_seed, self.rank = run_seed, rank
        self.seed = derive_seed(run_seed, rank)
        self.offset = 0
        self.calls = 0
        self._log = log
        self._lock = threading.Lock()

    def __call__(self, counters):
        if type(counters) is not int or counters <= 0:
            raise ValueError("counters must be a positive int")
        with self._lock:
            offset = self.offset
            if offset + counters > _COUNTER_LIMIT:
                raise OverflowError("dgrad SR Philox counter space exhausted")
            self.offset = offset + counters
            self.calls += 1
            calls = self.calls
        if self._log is not None and calls & (calls - 1) == 0:
            self._log(
                f"[lumen mxfp4 dgrad SR] rank={self.rank} call={calls} "
                f"seed={self.seed:#018x} offset={offset} counters={counters}",
                flush=True,
            )
        return self.seed, offset


_STREAM = None
_STREAM_LOCK = threading.Lock()


def _global_rank():
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _run_seed():
    value = os.environ.get(SEED_ENV)
    if value:
        return int(value, 0)
    try:
        from megatron.training import get_args

        return int(get_args().seed)
    except (ImportError, AssertionError, AttributeError):
        return 1234


def stream():
    """The process stream when ``LUMEN_MXFP4_DGRAD_SR=1``, else None."""
    global _STREAM
    if not enabled():
        return None
    with _STREAM_LOCK:
        if _STREAM is None:
            _STREAM = DgradSRStream(_run_seed(), _global_rank())
            print(
                f"[lumen mxfp4 dgrad SR] enabled rank={_STREAM.rank} "
                f"run_seed={_STREAM.run_seed} seed={_STREAM.seed:#018x}",
                flush=True,
            )
        return _STREAM


def reset():
    """Drop the process stream (tests only)."""
    global _STREAM
    with _STREAM_LOCK:
        _STREAM = None
