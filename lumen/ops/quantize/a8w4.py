"""
A8W4 native compute path for Qwen3-8B RL training on gfx950 (MI350X).  v5.

Precision contract:
  forward:  MXFP8 E4M3 1×32 activation  ×  MXFP4 E2M1 1×32-per-row weight
  dgrad:    MXFP8 E4M3 1×32 dY          ×  packed MXFP4^T  (A8W4)
  wgrad:    MXFP4 E2M1 1×32 dY^T        ×  MXFP4 E2M1 1×32 X^T  (A4W4)

Weight quantization kernel:
  aiter.ops.triton.quant.quant.dynamic_mxfp4_quant
  → _dynamic_mxfp4_quant_kernel, MXFP4_QUANT_BLOCK_SIZE=32, axis=-1
  → scale shape [N, K//32], one E8M0 per row per 32-K group  (1×32 per-row)
  Same kernel contributed to AITER and used by Lumen pretraining activation path.

Activation / grad quantization:
  forward / dgrad act:  dynamic_mxfp8_quant (gluon backend, 1×32 FP8 E4M3)
  wgrad act:            dynamic_mxfp4_quant  (1×32 FP4 E2M1, same as weight)

wgrad GEMM: gemm_afp4wfp4 — exact same kernel as Lumen mxfp4 pretraining wgrad.

Interface: forward_core / backward_core matching Lumen's existing mxfp4 convention.
           linear.py calls these; it handles BF16 weight grad accumulation.

Norm layers (q_norm, k_norm, input_layernorm, post_attention_layernorm) are
element-wise RMSNorm — not Linear, never enter this path, stay BF16.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Callable

import torch

_logger = logging.getLogger(__name__)

_BACKEND = os.environ.get("LUMEN_A8W4_MATH_BACKEND", "native_mxfp8_mxfp4")

_lock = threading.Lock()
_gemm_a8w4 = None  # gemm_afp8wfp4  (forward / dgrad)
_gemm_a4w4 = None  # gemm_afp4wfp4  (wgrad — same dispatch as pretraining)
_quant_fp8 = None  # dynamic_mxfp8_quant (activation 1×32 FP8)
_quant_fp4 = None  # dynamic_mxfp4_quant (weight / grad 1×32 FP4)


def _probe_a8w4():
    global _gemm_a8w4, _gemm_a4w4, _quant_fp8, _quant_fp4
    if _gemm_a8w4 is not None:
        return
    with _lock:
        if _gemm_a8w4 is not None:
            return
        if _BACKEND != "native_mxfp8_mxfp4":
            raise RuntimeError(
                f"LUMEN_A8W4_MATH_BACKEND must be 'native_mxfp8_mxfp4', got {_BACKEND!r}"
            )
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if get_gfx_runtime() != "gfx950":
            raise RuntimeError("Native A8W4 requires gfx950 (MI350X/CDNA4)")
        from aiter.ops.triton.gemm.basic.gemm_afp8wfp4 import gemm_afp8wfp4
        from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
        from aiter.ops.triton.quant.quant import (
            dynamic_mxfp8_quant,
            dynamic_mxfp4_quant,  # 1×32 per-row (not blockscale)
        )

        _gemm_a8w4 = gemm_afp8wfp4
        _gemm_a4w4 = gemm_afp4wfp4
        _quant_fp8 = dynamic_mxfp8_quant
        _quant_fp4 = dynamic_mxfp4_quant
        _logger.info(
            "A8W4_NATIVE pid=%d  forward=MXFP8×MXFP4_SCALE_MFMA"
            "  wgrad=A4W4_1x32  weight_scale=1x32_per_row",
            os.getpid(),
        )


# ── weight quantization: 1×32 per-row ─────────────────────────────────────────


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1×32 per-row FP4 weight quantization.

    Uses aiter's dynamic_mxfp4_quant (_dynamic_mxfp4_quant_kernel, axis=-1):
    each row N has its own E8M0 scale per 32-element K group.
    Scale shape: [N, K//32].  Packed: [N, K//2] uint8.
    """
    _probe_a8w4()
    return _quant_fp4(w.to(torch.bfloat16).contiguous())


def prepare_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (packed, scales) in 1×32 format for forward_prepared / ATOM inference."""
    N, K_half = packed.shape
    expected_scales = (N, K_half * 2 // 32)
    if scales.shape != expected_scales:
        raise ValueError(
            f"Expected 1×32 scales {expected_scales}, got {tuple(scales.shape)}"
        )
    return packed, scales


# ── quantization helpers ──────────────────────────────────────────────────────


def _quant_act_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _probe_a8w4()
    return _quant_fp8(x, backend="gluon")


def _quant_act_fp4(
    x: torch.Tensor,
    use_sr: bool = False,
    philox_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP4 E2M1 1×32 per-row.

    use_sr=True: stochastic rounding, mirrors Lumen pretraining
    convert_to_mxfp4(axis=-1, use_sr=True) for the gradient operand.
    Falls back to deterministic rounding if gfx950 or seed unavailable.
    """
    _probe_a8w4()
    xc = x.to(torch.bfloat16).contiguous()
    if use_sr and philox_seed is not None:
        try:
            return _quant_fp4(xc, use_sr=True, philox_seed=philox_seed)
        except Exception:  # noqa: BLE001
            pass
    return _quant_fp4(xc)


# ── weight transpose (for dgrad, cached per optimizer step) ───────────────────


def _transpose_w4(
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode → transpose → re-quantize (1×32).  Run once per optimizer step."""
    N, Kh = packed.shape
    K = Kh * 2
    TABLE = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    p = packed.view(torch.uint8)
    codes = torch.stack([(p & 0xF).long(), (p >> 4).long()], dim=-1).reshape(N, K)
    s_exp = scales.to(torch.float32).repeat_interleave(32, dim=1)  # [N, K]
    w_bf16 = torch.ldexp(TABLE[codes], (s_exp.int() - 127)).to(torch.bfloat16)
    return quantize_weight(w_bf16.T.contiguous())  # [K, N//2], [K, N//32]


# ── inference forward (ATOM rollout, no autograd) ────────────────────────────


def forward_prepared(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    row_scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    A8W4 forward for ATOM inference (no gradient).
    Returns (output, x_fp8, x_scales).
    """
    _probe_a8w4()
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    x_fp8, x_scales = _quant_act_fp8(flat)
    out = _gemm_a8w4(x_fp8, packed_weight, x_scales, row_scales, dtype=dtype)
    return out.reshape(*x.shape[:-1], packed_weight.shape[0]), x_fp8, x_scales


# ── Lumen training interface: forward_core / backward_core ───────────────────
#
# linear.py calls forward_core in its _run_mxfp4_forward, and backward_core
# in _mxfp4_backward_core.  The interface matches the existing a8w4 convention:
#   forward_core returns the output tensor and stores everything in ctx.
#   backward_core returns (dx, compute_wgrad) where compute_wgrad() → dW.


def forward_core(
    ctx,
    x: torch.Tensor,
    weight_desc,
    *,
    n_out: int,
    k_in: int,
    needs_wgrad: bool,
    **_unused,
) -> torch.Tensor:
    """
    A8W4 training forward.

    weight_desc.data:  packed [N, K//2] uint8  (1×32 FP4, pre-quantized)
    weight_desc.scale: [N, K//32] uint8 E8M0   (1×32 per-row)
    """
    _probe_a8w4()
    packed_w = weight_desc.data.view(torch.uint8)
    row_scales = weight_desc.scale.view(torch.uint8)

    flat = x.reshape(-1, k_in).contiguous()
    x_fp8, x_scales = _quant_act_fp8(flat)
    out = _gemm_a8w4(
        x_fp8,
        packed_w,
        x_scales,
        row_scales,
        dtype=x.dtype if x.is_floating_point() else torch.bfloat16,
    )

    ctx.save_for_backward(x_fp8, x_scales, packed_w, row_scales)
    ctx.a8w4 = True
    ctx.a8w4_input_shape = tuple(x.shape)
    ctx.a8w4_dtype = out.dtype
    ctx.a8w4_needs_wgrad = needs_wgrad
    return out.reshape(*x.shape[:-1], n_out)


def backward_core(
    ctx,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, Callable]:
    """
    A8W4 training backward.

    Returns (dx, compute_wgrad) following Lumen's backward_core convention.
    compute_wgrad() returns dW as BF16 [N, K]; linear.py accumulates it to weight.grad.

    dgrad: A8W4  (MXFP8 dY × packed MXFP4 W^T)
    wgrad: A4W4  (MXFP4 dY^T × MXFP4 X^T, 1×32 along reduction axis M)
           Mirrors Lumen pretraining wgrad: convert_to_mxfp4 / axis=-1.
    """
    x_fp8, x_scales, packed_w, row_scales = ctx.saved_tensors
    dtype = ctx.a8w4_dtype

    # ── dgrad  dX = dY × W^T  (A8W4) ────────────────────────────────────────
    dY_flat = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
    dY_fp8, dY_scales = _quant_act_fp8(dY_flat)
    packed_wt, scales_wt = _transpose_w4(packed_w, row_scales)
    dx = _gemm_a8w4(dY_fp8, packed_wt, dY_scales, scales_wt, dtype=dtype).reshape(
        ctx.a8w4_input_shape
    )

    # ── wgrad  dW = dY^T × X  (A4W4, 1×32 both operands) ───────────────────
    # gemm_afp4wfp4(A, B) computes A @ B^T.
    # Want dY^T @ X  →  call gemm_afp4wfp4(dY^T, X^T) = dY^T @ (X^T)^T = dY^T @ X ✓
    # Reduction axis = M (token dim); 1×32 quantization along that axis.
    # Same structure as Lumen pretraining:
    #   grad_t_fp4 from convert_to_mxfp4(dY.T, axis=-1, use_sr=True)
    #   input_t_fp4 from convert_to_mxfp4(X.T, axis=-1, use_sr=False)
    x_2d = x_fp8.to(torch.bfloat16)  # [M, K]
    dY_2d = dY_flat.to(torch.bfloat16)  # [M, N]
    needs_wgrad = getattr(ctx, "a8w4_needs_wgrad", True)

    if needs_wgrad:

        def compute_wgrad():
            import random
            # grad side: SR (mirrors Lumen pretraining convert_to_mxfp4 use_sr=True)
            # input side: deterministic (use_sr=False)
            dYt_fp4, dYt_scales = _quant_act_fp4(
                dY_2d.T.contiguous(),
                use_sr=True,
                philox_seed=random.randint(0, 2**31 - 1),
            )  # [N, M//2]
            xt_fp4, xt_scales = _quant_act_fp4(x_2d.T.contiguous())  # [K, M//2]
            return _gemm_a4w4(
                dYt_fp4, xt_fp4, dYt_scales, xt_scales, dtype=torch.bfloat16
            )  # [N, K]

    else:

        def compute_wgrad():
            return None

    return dx, compute_wgrad
