# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""``convert_to_mxfp4_2d`` must match the documented Even recipe bit for bit.

The 32x32 weight recipe is frozen in the RL contract: tile amax, E8M0 scale
rounded half-to-even, RNE payload. The kernel has to reproduce that exactly,
because training and rollout both build their weights through it and a silent
one-binade difference is a policy change, not a tuning detail.

The reference here is plain tensor arithmetic plus AITER's documented formula
(``f32_to_mx_e8m0_scale`` / ``f32_to_mxfp4``), not the kernel under test.
"""

import pytest
import torch

from aiter.utility import fp4_utils
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt
from lumen.ops.quantize import convert_to_mxfp4_2d

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_BLOCK = 32


def _reference_quantize(weight: torch.Tensor):
    n, k = weight.shape
    tiles = weight.float().reshape(n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    amax = tiles.abs().amax(dim=(1, 3)).contiguous()
    scale_bytes = fp4_utils.f32_to_mx_e8m0_scale(
        amax, mode=MxScaleRoundModeInt.Even, dtype=MxDtypeInt.FP4_E2M1
    )
    scale_f32 = fp4_utils.e8m0_to_f32(scale_bytes).view(n // _BLOCK, 1, k // _BLOCK, 1)
    scaled = (tiles / scale_f32).reshape(n, k)
    payload = fp4_utils.f32_to_mxfp4(scaled).view(torch.uint8)
    return payload, scale_bytes.view(torch.uint8)


def _values(n, k, kind, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "randn":
        return torch.randn(n, k, generator=generator, device="cuda", dtype=torch.bfloat16) * 0.02
    if kind == "zeros":
        return torch.zeros(n, k, device="cuda", dtype=torch.bfloat16)
    if kind == "pow2":
        exponent = torch.randint(-8, 8, (n, k), generator=generator, device="cuda")
        return torch.pow(2.0, exponent.float()).to(torch.bfloat16)
    if kind == "huge":
        return torch.randn(n, k, generator=generator, device="cuda", dtype=torch.bfloat16) * 1e4
    raise ValueError(kind)


@_CUDA
@pytest.mark.parametrize("n,k", [(2048, 2048), (4096, 4096), (512, 4096), (4096, 1024)])
@pytest.mark.parametrize("kind", ["randn", "zeros", "pow2", "huge"])
def test_weight_quantization_matches_the_even_reference(n, k, kind):
    weight = _values(n, k, kind, seed=17).contiguous()

    payload, scale = convert_to_mxfp4_2d(weight, block_size=_BLOCK, use_sr=False)
    ref_payload, ref_scale = _reference_quantize(weight)

    assert torch.equal(
        payload.contiguous().view(torch.uint8), ref_payload
    ), f"payload differs for {n}x{k} {kind}"
    assert torch.equal(
        scale.contiguous().view(torch.uint8), ref_scale
    ), f"scale differs for {n}x{k} {kind}"


@_CUDA
def test_roundup_would_not_satisfy_the_same_assertion():
    """Negative control: a RoundUp scale must fail, so the test can see drift.

    Without this, a green bitwise test proves only that both sides call the same
    function.
    """
    weight = _values(2048, 2048, "randn", seed=23).contiguous()
    payload, _ = convert_to_mxfp4_2d(weight, block_size=_BLOCK, use_sr=False)

    n, k = weight.shape
    tiles = weight.float().reshape(n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    amax = tiles.abs().amax(dim=(1, 3)).contiguous()
    up_scale = fp4_utils.f32_to_mx_e8m0_scale(
        amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP4_E2M1
    ).view(torch.uint8)

    assert payload.numel() == up_scale.numel() * _BLOCK * _BLOCK // 2
    _, ref_scale = _reference_quantize(weight)
    assert not torch.equal(up_scale, ref_scale)
