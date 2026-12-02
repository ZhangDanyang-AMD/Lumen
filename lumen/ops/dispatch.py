# ruff: noqa: BLE001, F401, RUF100
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0
###############################################################################

"""Backend dispatcher with automatic ASM → Triton fallback.

All backends are AITER implementations. No torch.nn.functional fallbacks.
Each operator registers its available backends via :func:`try_backends`.
On each call the dispatcher walks the priority chain and returns the
first successful result, logging fallbacks as warnings.
"""

import functools
import logging
import os
from collections.abc import Callable
from enum import Enum
from typing import Any

import torch

_SKIP_BACKEND_SYNC = os.environ.get("LUMEN_SKIP_BACKEND_SYNC", "0") == "1"

_backend_cache: dict[str, int] = {}
_BACKEND_WARMUP_CALLS = 3

_IN_GRAPH_CAPTURE = False


def set_graph_capture_mode(active: bool):
    """Toggle graph-capture flag for dispatch safety."""
    global _IN_GRAPH_CAPTURE
    _IN_GRAPH_CAPTURE = active


try:
    from triton.compiler.errors import CompilationError as _TritonCompilationError
except ImportError:
    _TritonCompilationError = None

try:
    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
except ImportError:
    _TritonOutOfResources = None

logger = logging.getLogger(__name__)


class Backend(Enum):
    ASM = "asm"
    TRITON = "triton"
    GLUON = "gluon"
    HIPBLAS = "hipblas"


FALLBACK_ORDER = [Backend.ASM, Backend.TRITON]


# ---------------------------------------------------------------------------
# Lazy import helpers — detect available AITER sub-packages once
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_norm():
    try:
        from aiter.ops.triton.normalization.norm import layer_norm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_rmsnorm():
    try:
        from aiter.ops.triton.normalization.rmsnorm import rms_norm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_gemm():
    try:
        from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8 as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_gemm_bf16():
    try:
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import (
            gemm_a16w16 as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_tuned_gemm_bf16():
    try:
        from aiter.tuned_gemm import gemm_a16w16 as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_asm_norm():
    try:
        from aiter.ops.norm import layernorm2d_with_add_asm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_quant():
    """Check if AITER HIP quant ops are available."""
    try:
        from aiter.ops.quant import per_tensor_quant_hip as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_quant():
    """Check if AITER Triton quant ops are available."""
    try:
        from aiter.ops.quant import per_tensor_quant_triton as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_hipblas():
    """Check if AITER hipBLASLt GEMM ops are available."""
    try:
        from aiter.ops.gradlib import hipb_mm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_hipblas_fp8_output() -> bool:
    """Check if ``torch._scaled_mm`` supports FP8 output dtype.

    Uses ``torch._scaled_mm`` (not ``hipb_mm``) for FP8 output because
    hipb_mm's ``out_dtype=FP8`` corrupts the hipBLASLt tuning cache.
    This probe verifies the API exists without running a real GEMM.
    """
    try:
        return hasattr(torch, "_scaled_mm")
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_quant():
    try:
        from aiter.ops.triton.quant.fused_fp8_quant import (
            fused_rms_fp8_per_tensor_static_quant as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_silu_mul_fp8():
    """True if AITER fused SwiGLU + per-tensor FP8 quant kernel is importable."""
    try:
        from aiter.ops.triton.quant.fused_fp8_quant import (
            fused_silu_mul_fp8_per_tensor_static_quant as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_gmm():
    try:
        from aiter.ops.triton.gmm import gmm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_deepgemm():
    try:
        from aiter.ops.deepgemm import deepgemm as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_gemm_mxfp8():
    """Check if AITER Triton MXFP8 GEMM is available."""
    try:
        from aiter.ops.triton.gemm.basic.gemm_mxfp8 import gemm_mxfp8 as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_gemm_mxfp4():
    """Check if AITER Triton MXFP4 GEMM (gemm_afp4wfp4) is available."""
    try:
        from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
            gemm_afp4wfp4 as _,  # noqa: F401
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_gemm_mxfp4_preshuffle():
    """Check if AITER Triton MXFP4 GEMM with shuffled operands is available."""
    try:
        from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
            gemm_afp4wfp4_preshuffle as _,  # noqa: F401
        )
        from aiter.ops.triton.utils.shuffle import (  # noqa: F401
            shuffle_scale_gemm as _s,
        )
        from aiter.ops.triton.utils.shuffle import (
            shuffle_weight as _w,
        )

        del _w
        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_gemm_mxfp4_asm():
    """Check if AITER's prebuilt A4W4 ASM/CK MXFP4 GEMM is available."""
    try:
        from aiter import gemm_a4w4 as _  # noqa: F401
        from aiter.ops.gemm_op_a4w4 import get_GEMM_config as _c  # noqa: F401
        from aiter.ops.shuffle import shuffle_weight as _w  # noqa: F401
        from aiter.ops.triton.utils.shuffle import (
            shuffle_scale_gemm as _s,  # noqa: F401
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_rope_cached():
    """Check if AITER Triton cached RoPE (SBHD layout) is available."""
    try:
        from aiter.ops.triton.rope.rope import rope_cached_fwd as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_rope_cached_2c():
    """Check if AITER Triton cached RoPE 2-component (THD Q+K) is available."""
    try:
        from aiter.ops.triton.rope.rope import (
            rope_cached_thd_positions_2c_fwd as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_rope_2d():
    """Check if AITER Triton 2D RoPE is available."""
    try:
        from aiter.ops.triton.rope.rope import rope_fwd_2d as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_rope_3d():
    """Check if AITER Triton 3D RoPE is available."""
    try:
        from aiter.ops.triton.rope.rope import rope_fwd_3d as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_moe_topk_softmax():
    """Check if AITER fused topk+softmax ASM kernel is available."""
    try:
        from aiter.ops.moe_op import topk_softmax as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_softmax_topk():
    """Check if AITER softmax_topk HIP binding is available."""
    try:
        from aiter.ops.moe_op import softmax_topk as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_moe_aux_loss():
    """Check if AITER Triton moe_aux_loss kernels are available."""
    try:
        from aiter.ops.triton.moe.moe_aux_loss import (
            moe_aux_loss_bwd as _bwd,
        )
        from aiter.ops.triton.moe.moe_aux_loss import (
            moe_aux_loss_fwd as _fwd,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_moe_sorting():
    """Check if AITER moe_sorting HIP kernel is available."""
    try:
        from aiter.ops.moe_sorting import moe_sorting_fwd as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_moe_sum():
    """Check if AITER moe_sum ASM kernel is available."""
    try:
        from aiter.ops.moe_op import moe_sum as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_moe_gemm_per_token():
    """Check if AITER fused per-token MOE GEMM is available."""
    try:
        from aiter.ops.triton.moe.moe_gemm_per_token import (
            moe_gemm_per_token as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_moe_gemm_mxfp8():
    """Check if AITER fused MXFP8 MOE GEMM is available."""
    try:
        from aiter.ops.triton.moe.moe_gemm_mxfp8 import (
            moe_gemm_mxfp8 as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_moe_align():
    """Check if AITER Triton MoE block alignment kernel is available."""
    try:
        from aiter.ops.triton.moe.moe_align_block_size import (
            moe_align_block_size_triton as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_triton_fused_moe():
    """Check if AITER Triton fused MoE (sort+GEMM) kernel is available."""
    try:
        from aiter.ops.triton.moe.moe_op import fused_moe as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_gated():
    """Check if AITER Triton fused gated feed-forward is available."""
    try:
        from aiter.ops.triton.gemm.feed_forward import (
            ff_a16w16_fused_gated as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_ungated():
    """Check if AITER Triton fused ungated feed-forward is available."""
    try:
        from aiter.ops.triton.gemm.feed_forward import (
            ff_a16w16_fused_ungated as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_swiglu():
    """Check if AITER Triton fused SwiGLU fwd/bwd kernels are available."""
    try:
        from aiter.ops.triton.activation import swiglu_fwd as _  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fast_transpose():
    """Check if AITER Triton fast 2D transpose kernel is available."""
    try:
        from aiter.ops.triton.quant.fast_transpose import (
            fast_transpose_2d as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_add_rmsnorm_pad():
    """Check if AITER Triton fused add+RMSNorm+pad kernel is available."""
    try:
        from aiter.ops.triton.normalization.fused_add_rmsnorm_pad import (
            fused_add_rmsnorm_pad as _,
        )

        return True
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_aiter_fused_gemm_blockscale_mul_add():
    """Check if AITER fused blockscale GEMM + mul/add epilogue is available."""
    try:
        from aiter.ops.triton.gemm.fused.fused_gemm_a8w8_blockscale_mul_add import (  # noqa: F401
            fused_gemm_a8w8_blockscale_mul_add as _,
        )

        return True
    except (ImportError, OSError):
        return False


# ---------------------------------------------------------------------------
# Core fallback dispatcher
# ---------------------------------------------------------------------------


def try_backends(
    backends: list[tuple[Backend, Callable]],
    *args,
    op_name: str = "op",
    **kwargs,
) -> Any:
    """Try each ``(backend, fn)`` pair in order; return first success.

    On ``RuntimeError``, ``NotImplementedError``, ``TypeError``,
    ``ValueError``, ``IndexError``, ``KeyError``, or Triton
    ``CompilationError`` from a backend, logs a warning and falls
    through to the next.  ``IndexError`` / ``KeyError`` are included
    because AITER JIT wrappers raise ``map::at`` when a kernel config
    lookup fails.  If all fail, raises the last exception.

    After a backend succeeds ``_BACKEND_WARMUP_CALLS`` consecutive times
    for a given ``op_name``, the winning index is cached and subsequent
    calls skip the fallback chain entirely.

    ``torch.cuda.synchronize()`` is issued during warmup for error
    detection.  After warmup (or when ``LUMEN_SKIP_BACKEND_SYNC=1``),
    sync is skipped to reduce host-device round-trip overhead.
    """
    _catchable = (
        RuntimeError,
        NotImplementedError,
        TypeError,
        ValueError,
        IndexError,
        KeyError,
    )
    if _TritonCompilationError is not None:
        _catchable = _catchable + (_TritonCompilationError,)
    if _TritonOutOfResources is not None:
        _catchable = _catchable + (_TritonOutOfResources,)

    cached_idx = _backend_cache.get(op_name)
    if cached_idx is not None and cached_idx < len(backends):
        _, fn = backends[cached_idx]
        return fn(*args, **kwargs)

    if _IN_GRAPH_CAPTURE:
        raise RuntimeError(
            f"{op_name}: no cached backend during CUDA graph capture. "
            "Run warmup before graph capture."
        )

    last_exc = None
    for i, (backend, fn) in enumerate(backends):
        try:
            result = fn(*args, **kwargs)
            if (
                torch.cuda.is_available()
                and not _SKIP_BACKEND_SYNC
                and not _IN_GRAPH_CAPTURE
            ):
                torch.cuda.synchronize()

            hit_count = _backend_cache.get(op_name + ":hits", 0) + 1
            prev_idx = _backend_cache.get(op_name + ":prev", i)
            if prev_idx == i:
                _backend_cache[op_name + ":hits"] = hit_count
            else:
                _backend_cache[op_name + ":hits"] = 1
            _backend_cache[op_name + ":prev"] = i

            if hit_count >= _BACKEND_WARMUP_CALLS:
                _backend_cache[op_name] = i
                logger.debug(
                    "%s: locked to %s backend (index %d) after %d successes",
                    op_name,
                    backend.value,
                    i,
                    hit_count,
                )

            return result
        except _catchable as exc:
            logger.warning(
                "%s: %s backend failed (%s), trying next...",
                op_name,
                backend.value,
                exc,
            )
            _backend_cache.pop(op_name, None)
            _backend_cache.pop(op_name + ":hits", None)
            _backend_cache.pop(op_name + ":prev", None)
            last_exc = exc
    raise RuntimeError(
        f"{op_name}: all AITER backends exhausted. Last error: {last_exc}"
    ) from last_exc


def build_fallback_chain(
    candidates: dict[Backend, Callable | None],
    order: list[Backend] = FALLBACK_ORDER,
) -> list[tuple[Backend, Callable]]:
    """Build an ordered list of (backend, callable) from candidates.

    ``None`` values (unavailable backends) are skipped.
    """
    chain = []
    for b in order:
        fn = candidates.get(b)
        if fn is not None:
            chain.append((b, fn))
    return chain


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_w4a16():
    """Resolve the explicit quantized expert API without importing kernels."""
    try:
        from aiter.ops.triton.moe.sonic_mxfp4 import moe_pre_routed_w4a16

        return moe_pre_routed_w4a16
    except (ImportError, OSError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a4w4():
    """Resolve the explicit activation-and-weight MXFP4 expert API."""
    try:
        from aiter.ops.triton.moe.sonic_mxfp4 import moe_pre_routed_a4w4

        return moe_pre_routed_a4w4
    except (ImportError, OSError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a4w4_bf16_main_grad():
    """Resolve versioned BF16 Wgrad direct accumulation through the public API."""
    try:
        from aiter.ops.triton.gemm.grouped.bf16_wgrad import grouped_bf16_wgrad
        from aiter.ops.triton.moe import sonic_mxfp4

        if getattr(sonic_mxfp4, "BF16_WGRAD_MAIN_GRAD_API_VERSION", 0) != 1:
            return None
        if not callable(grouped_bf16_wgrad):
            return None
        return functools.partial(sonic_mxfp4.moe_pre_routed_a4w4, wgrad_mode="bf16")
    except (ImportError, OSError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a4w4_wgrad():
    """Resolve the versioned native MXFP4 Wgrad API, never a private kernel."""
    try:
        from aiter.ops.triton.gemm.grouped.mxfp4_wgrad import grouped_mxfp4_wgrad
        from aiter.ops.triton.moe import sonic_mxfp4

        if getattr(sonic_mxfp4, "MXFP4_WGRAD_API_VERSION", 0) != 1:
            return None
        if not callable(grouped_mxfp4_wgrad):
            return None
        return functools.partial(sonic_mxfp4.moe_pre_routed_a4w4, wgrad_mode="mxfp4")
    except (ImportError, OSError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a4w4_wgrad_gluon():
    """Resolve the public native Gluon capability, not a kernel body."""
    try:
        from aiter.ops.triton.gemm.grouped.mxfp4_wgrad import MXFP4_WGRAD_BACKENDS
        from aiter.ops.triton.moe import sonic_mxfp4

        if getattr(sonic_mxfp4, "MXFP4_WGRAD_API_VERSION", 0) != 1:
            return None
        if "gluon" not in MXFP4_WGRAD_BACKENDS:
            return None
        return functools.partial(
            sonic_mxfp4.moe_pre_routed_a4w4,
            wgrad_mode="mxfp4",
            wgrad_backend="gluon",
        )
    except (ImportError, OSError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a8w4():
    """Resolve the MXFP8-activation x MXFP4-weight expert API."""
    try:
        from aiter.ops.triton.moe.sonic_mxfp4 import moe_pre_routed_a8w4

        return moe_pre_routed_a8w4
    except (ImportError, OSError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_a8w4f():
    """Resolve the FP8xFP4 forward + BF16-activation dgrad expert API."""
    try:
        from aiter.ops.triton.moe.sonic_mxfp4 import moe_pre_routed_a8w4f

        return moe_pre_routed_a8w4f
    except (ImportError, OSError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_pre_routed_mapped():
    """Resolve the versioned public mapped dual-quant expert API."""
    try:
        from aiter.ops.triton.moe import sonic_mxfp4

        if getattr(sonic_mxfp4, "MAPPED_DUAL_QUANT_API_VERSION", 0) != 1:
            return None
        operation = sonic_mxfp4.moe_pre_routed_quantized_mapped
        return operation if callable(operation) else None
    except (ImportError, OSError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _probe_aiter_gemm_afp4wfp4_linear():
    """Dense MXFP4 linear via upstream ``gemm_afp4wfp4`` + ``dynamic_mxfp4_quant``.

    Returns ``(gemm, pack)`` where ``gemm(a_bf16, w_fp4, w_scales)`` quantizes the
    BF16 activation and multiplies, and ``pack(weight)`` returns
    ``((w_k, s_k), (w_n, s_n))`` for Fprop / Dgrad. No dedicated ``mxfp4_linear``
    wrapper is required.
    """
    try:
        import torch

        from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
        from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
    except (ImportError, OSError):
        return None

    def pack_weight(weight):
        if weight.ndim != 2:
            raise ValueError("weight must be [N, K]")
        return (
            dynamic_mxfp4_quant(weight.contiguous()),
            dynamic_mxfp4_quant(weight.t().contiguous()),
        )

    def gemm(a, w_fp4, w_scales):
        q, s = dynamic_mxfp4_quant(a.contiguous())
        return gemm_afp4wfp4(q, w_fp4, s, w_scales, torch.bfloat16)

    return gemm, pack_weight


# Back-compat alias for older call sites / tests.
_probe_aiter_mxfp4_linear = _probe_aiter_gemm_afp4wfp4_linear


@functools.lru_cache(maxsize=1)
def _probe_aiter_pack_pre_routed_weights():
    """Resolve the weight-packing helper used to cache packed experts per step."""
    try:
        from aiter.ops.triton.moe.sonic_mxfp4 import pack_pre_routed_weights

        return pack_pre_routed_weights
    except (ImportError, OSError):
        return None
