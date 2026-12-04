"""ATOM BF16 GEMM with an explicitly measured, opt-in OPUS dispatch policy."""
import functools
import importlib
import json
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _probe_aiter_atom_gemm():
    try:
        opus = importlib.import_module('aiter.ops.opus').opus_gemm
        tuned = importlib.import_module('aiter.tuned_gemm').tgemm.mm
    except (ImportError, AttributeError) as error:
        raise RuntimeError('Requested ATOM/OPUS BF16 GEMM capabilities are unavailable') from error
    return opus, tuned


@functools.lru_cache(maxsize=1)
def _policy():
    path = os.environ.get('LUMEN_ATOM_BF16_POLICY')
    if not path:
        raise RuntimeError('LUMEN_ATOM_BF16_POLICY must name the measured dispatch policy')
    policy = json.loads(Path(path).read_text())
    if policy.get('arch') != 'gfx950' or policy.get('dtype') != 'bfloat16':
        raise ValueError('Only the validated gfx950 BF16 dispatch policy is supported')
    for rule in policy['rules']:
        if rule['kid'] not in (315, 5008):
            raise ValueError('Unvalidated OPUS kernel in alignment policy')
    return policy


@functools.lru_cache(maxsize=256)
def _record_selection(m, n, k, backend):
    logger.info('ATOM_BF16_GEMM shape=(%d,%d,%d) backend=%s', m, n, k, backend)


def atom_bf16_gemm(input_2d, weight):
    """Compute ``[M,K] @ [N,K].T``; first-order autograd is owned by the caller.

    A matching policy rule launches its exact OPUS kid. Unmatched shapes retain
    ATOM's public tgemm; runtime/device errors propagate rather than falling back.
    """
    if input_2d.ndim != 2 or weight.ndim != 2 or input_2d.shape[1] != weight.shape[1]:
        raise ValueError('Expected compatible 2D MK and NK operands')
    if input_2d.dtype != torch.bfloat16 or weight.dtype != input_2d.dtype:
        raise ValueError('ATOM-aligned BF16 GEMM requires BF16 operands')
    if input_2d.device != weight.device or not input_2d.is_cuda:
        raise ValueError('BF16 operands must be on the same GPU')
    opus, tuned = _probe_aiter_atom_gemm()
    policy = _policy()
    m, k = input_2d.shape
    n = weight.shape[0]
    a, w = input_2d.contiguous(), weight.contiguous()
    for rule in policy['rules']:
        if n != rule['n'] or k != rule['k'] or not rule['m_min'] <= m <= rule['m_max']:
            continue
        if k % 128 or n % 16:
            raise ValueError('OPUS policy selected an unsupported N/K shape')
        if rule['kid'] == 315 and max(a.numel(), w.numel(), m * n) * 2 >= 2**32:
            raise ValueError('Non-4g-safe persistent OPUS buffer extent is too large')
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        _record_selection(m, n, k, 'opus_' + str(rule['kid']))
        return opus(a, w, out, kid=rule['kid'], split_k=0)
    # This is a deliberate shape-policy choice, not an exception fallback.
    _record_selection(m, n, k, 'atom_tgemm')
    return tuned(a, w, None)
