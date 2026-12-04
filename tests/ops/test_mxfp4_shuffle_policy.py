# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""MXFP4 shuffled-layout eligibility: which shapes may be offered the backend.

Kept apart from ``test_quantize.py`` on purpose. That module imports torchao at
module scope, while this policy reads nothing but ``.shape`` -- so these tests
need neither torchao nor an allocation and still run in the 8B RL container,
which carries no torchao at all. ``test_quantize.py`` keeps the end-to-end
shuffled-vs-plain parity checks that do need both.
"""

import os

import pytest
import torch

from lumen.ops.quantize import linear as linear_mod
from lumen.ops.quantize.linear import (
    _mxfp4_asm_supported,
    _mxfp4_preshuffle_eligible,
    _mxfp4_preshuffle_supported,
)


@pytest.mark.parametrize(
    "arch,M,N,K,expected",
    [
        ("gfx950", 2048, 28672, 4096, True),
        ("gfx950", 480, 4096, 12288, True),
        ("gfx950", 288, 4096, 12288, True),
        ("gfx950", 2048, 4096, 1024, True),
        ("gfx950", 410, 1024, 4096, False),
        ("gfx950", 410, 4096, 12288, False),
        ("gfx950", 229, 1024, 4096, False),
        ("gfx950", 2048, 28680, 4096, False),
        ("gfx950", 16, 28672, 4096, False),
        ("gfx950", 2048, 4096, 288, False),
        ("gfx1250", 48, 4096, 4096, True),
        ("gfx950", 48, 4096, 4096, False),
        ("gfx942", 2048, 28672, 4096, False),
    ],
    ids=[
        "gate_up",
        "wgrad_480",
        "wgrad_288",
        "down_proj_k1024",
        "fwd_410x1024",
        "wgrad_410",
        "fwd_229x1024",
        "odd_n",
        "short_m",
        "untilable_k",
        "gfx1250_stripe16",
        "gfx950_rejects_stripe16",
        "no_tiling_pair",
    ],
)
def test_preshuffle_supported_respects_scale_tiling(arch, M, N, K, expected):
    """Refuse shapes that AITER's scale shuffle cannot tile.

    ``_shuffle_scale_tile_gfx950`` builds its 7-D view from ``rows // 32`` and
    ``cols // 8`` -- floored, never padded -- so a shape that does not divide
    raises from the reshape: 410 rows by 128 scale columns asks for 52480
    elements in a 49152-element view. That is exactly how a real per-rank batch
    reached AITER at all once autotune stopped hiding the failure, because the
    static fallback had been offered a backend that cannot run the shape.

    CPU byte tensors are enough: the predicate reads only their shapes.
    """

    a_fp4 = torch.empty((M, K // 2), dtype=torch.uint8)
    w_fp4 = torch.empty((N, K // 2), dtype=torch.uint8)
    assert _mxfp4_preshuffle_supported(a_fp4, w_fp4, arch=arch) is expected


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the static policy asks the device for its arch"
)
def test_preshuffle_eligibility_rejects_untiled_scale_stripes():
    """The static (autotune-off) policy must fall through for a real per-rank M.

    Per-rank valid token counts of the captured batch are
    229/410/466/263/605/408/542 -- not one of them a multiple of 32 -- so with
    ``LUMEN_MXFP4_AUTOTUNE=0`` the shuffled backend used to be selected for
    shapes it cannot run. The weights here are above the size threshold, so the
    tiling is what decides.
    """
    if os.environ.get("LUMEN_MXFP4_PRESHUFFLE") is not None:
        pytest.skip("LUMEN_MXFP4_PRESHUFFLE overrides the policy this test pins down")

    def _operands(M, N, K):
        return (
            torch.empty((M, K // 2), dtype=torch.uint8),
            torch.empty((N, K // 2), dtype=torch.uint8),
        )

    assert not _mxfp4_preshuffle_eligible(*_operands(410, 28672, 4096))
    assert not _mxfp4_preshuffle_eligible(*_operands(229, 28672, 4096))
    assert _mxfp4_preshuffle_eligible(*_operands(288, 28672, 4096))


def test_preshuffle_env_zero_makes_the_backend_illegal(monkeypatch):
    """``LUMEN_MXFP4_PRESHUFFLE=0`` must remove the backend, not deprioritize it.

    The static fallback is ``candidates[0][0]``, so "not preferred" still lets a
    shape under the weight-size threshold land on the shuffled backend -- seen in
    the autotune-off replay, where a K=256 shape selected it while the size
    heuristic said no. Training that has to run the same kernel as the inference
    stack needs the backend gone from the candidate list, which is what the
    legality check reads.
    """
    a_fp4 = torch.empty((2048, 2048), dtype=torch.uint8)
    w_fp4 = torch.empty((4096, 2048), dtype=torch.uint8)
    assert _mxfp4_preshuffle_supported(a_fp4, w_fp4, arch="gfx950")

    monkeypatch.setattr(linear_mod, "_MXFP4_PRESHUFFLE_ENV", "0")
    assert not _mxfp4_preshuffle_supported(a_fp4, w_fp4, arch="gfx950")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the ASM check asks the device for its arch"
)
def test_asm_env_zero_makes_the_backend_illegal(monkeypatch):
    """``LUMEN_MXFP4_ASM=0`` must remove ASM, for the same reason as the shuffle.

    Being merely "not eligible" leaves a large weight free to take the first
    candidate anyway. ``_mxfp4_asm_tuned`` is stubbed so the assertion tests the
    switch and not this machine's tuned table.
    """
    a_fp4 = torch.empty((2048, 2048), dtype=torch.uint8)
    w_fp4 = torch.empty((4096, 2048), dtype=torch.uint8)

    monkeypatch.setattr(linear_mod, "_mxfp4_asm_tuned", lambda m, n, k: True)
    monkeypatch.setattr(linear_mod, "_MXFP4_ASM_ENV", None)
    assert _mxfp4_asm_supported(a_fp4, w_fp4)

    monkeypatch.setattr(linear_mod, "_MXFP4_ASM_ENV", "0")
    assert not _mxfp4_asm_supported(a_fp4, w_fp4)
