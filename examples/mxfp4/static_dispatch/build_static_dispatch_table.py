#!/usr/bin/env python3
"""Build the versioned MXFP4 static dispatch table from full-op-path benchmarks.

Only shapes/configurations that win on the **complete op path** (quant/transpose
prep + GEMM) and produce bit-identical output to the plain Triton kernel enter
the table.  The script is intentionally separate from training: building runs
once offline, the training path only reads the JSON table.

Typical use inside the gfx950 training container:

    LUMEN_MXFP4_FLYDSL=1 LUMEN_MXFP4_AUTOTUNE=0 \
    LUMEN_MXFP4_STATIC_DISPATCH=1 \
    python examples/mxfp4/static_dispatch/build_static_dispatch_table.py \
        --capture-dir /dev/shm/.../static-dispatch-capture \
        --m-grid 1120,1280,1536,2016,2304,2752,3264,3680,4992,5120 \
        --out lumen/ops/quantize/mxfp4_static_dispatch_table.json \
        --measurements-out /dev/shm/.../static-dispatch-measurements.json

``--capture-dir`` points at the JSONL audit logs from a short run with
``LUMEN_MXFP4_STATIC_DISPATCH_LOG_SIGNATURE=1`` and a missing/invalid table.
Those signatures carry the exact operand layout the training path produces;
this builder reproduces the operands and refuses to emit an entry when the
reproduced signature does not match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch


def _parse_csv_ints(text: str):
    return [int(part) for part in text.split(",") if part.strip()]


def _load_capture_signatures(capture_dir: Path):
    """Return {phase: {op_class: [signature dicts]}} from audit logs."""
    grouped = defaultdict(list)
    for path in sorted(capture_dir.glob("*.jsonl")):
        for line in path.read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            signature = record.get("signature")
            phase = record.get("phase")
            op_class = record.get("op_class")
            if not isinstance(signature, dict) or phase not in ("dgrad", "wgrad"):
                continue
            grouped[(phase, op_class)].append(signature)
    return grouped


def _layout_fingerprint(signature: dict) -> str:
    """Everything layout-defining except the (M-dependent) shape/stride values."""
    return json.dumps(
        {
            "a_dtype": signature["a"]["dtype"],
            "b_dtype": signature["b"]["dtype"],
            "a_shuffled": signature["a"]["shuffled"],
            "b_shuffled": signature["b"]["shuffled"],
            "scale_a_dim": signature["scale_a"]["dim"],
            "scale_b_dim": signature["scale_b"]["dim"],
            "scale_a_dtype": signature["scale_a"]["dtype"],
            "scale_b_dtype": signature["scale_b"]["dtype"],
            "scale_a_swizzled": signature["scale_a"]["swizzled"],
            "scale_b_swizzled": signature["scale_b"]["swizzled"],
            "block_size": signature["quant"]["block_size"],
        },
        sort_keys=True,
    )


def _template_flags(signature: dict) -> dict:
    return {
        "a_shuffled": bool(signature["a"]["shuffled"]),
        "b_shuffled": bool(signature["b"]["shuffled"]),
        "scale_a_swizzled": bool(signature["scale_a"]["swizzled"]),
        "scale_b_swizzled": bool(signature["scale_b"]["swizzled"]),
    }


def _quant_act(x):
    from lumen.ops.quantize.ops import convert_to_mxfp4

    fp4, scale = convert_to_mxfp4(x, block_size=32, axis=-1, use_sr=False)
    return fp4, scale


def _mark_if(condition, tensor, scale=False):
    if not condition:
        return
    from lumen.ops.quantize.linear import (
        _mark_mxfp4_data_shuffled,
        _mark_mxfp4_scale_swizzled,
    )

    if scale:
        _mark_mxfp4_scale_swizzled(tensor)
    else:
        _mark_mxfp4_data_shuffled(tensor)


def build_dgrad_case(layer, m, rng):
    """Operands exactly like ``_mxfp4_forward_core`` + dgrad dispatch."""
    from lumen.ops.quantize.linear import (
        _MXFP4_RHT_G,
        _get_mxfp4_rht_sign,
        _mxfp4_can_fuse_b_shuffle,
        _mxfp4_can_fuse_scale_swizzle,
        _unswizzle_mxfp4_scale,
    )
    from lumen.ops.quantize.ops import (
        convert_from_mxfp4,
        convert_from_mxfp4_2d,
        convert_to_mxfp4_2d,
        dual_layout_quant_mxfp4,
        transpose_packed_fp4,
    )

    n_out, k_in = LAYERS[layer]
    g = torch.randn(m, n_out, device="cuda", dtype=torch.bfloat16) * 0.02
    w = torch.randn(n_out, k_in, device="cuda", dtype=torch.bfloat16) * 0.02
    weight_packed, weight_scale = convert_to_mxfp4_2d(
        w, block_size=32, use_sr=False, shuffle_data=False
    )
    weight_scale_t = weight_scale.t().contiguous()
    fuse_weight_t = _mxfp4_can_fuse_b_shuffle((m, k_in, n_out), k_in, n_out // 2)
    weight_t = transpose_packed_fp4(
        weight_packed, shuffle_data=fuse_weight_t, in_shuffled=False
    )
    _mark_if(fuse_weight_t, weight_t)

    sign = _get_mxfp4_rht_sign(g.device)
    fuse_grad_swizzle = _mxfp4_can_fuse_scale_swizzle(
        (m, n_out // 32), (n_out, m // 32)
    )

    def prep():
        grad_fp4, grad_scale, _, _ = dual_layout_quant_mxfp4(
            g,
            sign,
            block_size=32,
            g=_MXFP4_RHT_G,
            use_sr_row=True,
            use_sr_transposed=True,
            swizzle_scale=fuse_grad_swizzle,
        )
        _mark_if(fuse_grad_swizzle, grad_scale, scale=True)
        return grad_fp4, weight_t, grad_scale, weight_scale_t

    args = prep()
    # Independent reference: the un-quantized BF16 sources, not the FP4 operands.
    ref = g.float() @ w.float()
    return {"prep": prep, "args": args, "ref": ref, "phase": "dgrad"}


def build_wgrad_case(layer, tokens, rng):
    """Operands exactly like the forward wgrad activation operand + wgrad dispatch.

    Two real paths exist: the fused forward operand (saved for backward) and the
    non-fused fallback that rebuilds the transposed activation in backward.  The
    benchmark reproduces whichever path the training shape actually takes.
    """
    from lumen.ops.quantize.linear import (
        _MXFP4_RHT_G,
        _get_mxfp4_rht_sign,
        _is_mxfp4_scale_swizzled,
        _mxfp4_can_fuse_scale_swizzle,
        _mxfp4_wgrad_activation_operand,
        _unswizzle_mxfp4_scale,
    )
    from lumen.ops.quantize.ops import (
        convert_from_mxfp4,
        convert_to_mxfp4,
        dequant_hadamard_quant_mxfp4,
        dual_layout_quant_mxfp4,
    )

    n_out, k_in = LAYERS[layer]
    g = torch.randn(tokens, n_out, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(tokens, k_in, device="cuda", dtype=torch.bfloat16) * 0.02
    input_2d = x.reshape(-1, k_in).contiguous()
    sign = _get_mxfp4_rht_sign(g.device)

    fuse_input_swizzle = k_in % 32 == 0 and _mxfp4_can_fuse_scale_swizzle(
        (tokens, k_in // 32)
    )
    fuse_grad_swizzle = _mxfp4_can_fuse_scale_swizzle(
        (tokens, n_out // 32), (n_out, tokens // 32)
    )
    fuse_act_swizzle = _mxfp4_can_fuse_scale_swizzle((k_in, tokens // 32))

    forward_operand = _mxfp4_wgrad_activation_operand(
        input_2d, n_out, "mxfp4", fuse_input_swizzle, True
    )
    if forward_operand is not None:
        path = "fused_forward_operand"
    else:
        path = "backward_rebuild"
        input_fp4, input_scale = convert_to_mxfp4(
            input_2d, block_size=32, axis=-1, use_sr=False,
            swizzle_scale=fuse_input_swizzle,
        )
        if fuse_input_swizzle:
            _mark_if(True, input_scale, scale=True)

    def _forward_b():
        if path == "fused_forward_operand":
            operand = _mxfp4_wgrad_activation_operand(
                input_2d, n_out, "mxfp4", fuse_input_swizzle, True
            )
            if operand is None:
                raise RuntimeError("wgrad forward operand changed availability")
            _, b_fp4, b_scale, b_shuffled = operand
            _mark_if(b_shuffled, b_fp4)
            return b_fp4, b_scale
        b_fp4, b_scale = dequant_hadamard_quant_mxfp4(
            input_fp4,
            input_scale,
            sign,
            block_size=32,
            g=_MXFP4_RHT_G,
            use_sr=False,
            swizzle_scale=fuse_act_swizzle,
            shuffle_data=False,
            in_scale_swizzled=_is_mxfp4_scale_swizzled(input_scale),
        )
        _mark_if(fuse_act_swizzle, b_scale, scale=True)
        return b_fp4, b_scale

    def prep():
        _, _, grad_t_fp4, grad_t_scale = dual_layout_quant_mxfp4(
            g,
            sign,
            block_size=32,
            g=_MXFP4_RHT_G,
            use_sr_row=True,
            use_sr_transposed=True,
            swizzle_scale=fuse_grad_swizzle,
        )
        _mark_if(fuse_grad_swizzle, grad_t_scale, scale=True)
        b_fp4, b_scale = _forward_b()
        return grad_t_fp4, b_fp4, grad_t_scale, b_scale

    args = prep()
    # Independent reference: the un-quantized BF16 sources.
    ref = g.float().t() @ x.float()
    return {
        "prep": prep,
        "args": args,
        "ref": ref,
        "phase": "wgrad",
        "path": path,
    }


LAYERS = {
    "qkv": (6144, 4096),
    "o_proj": (4096, 4096),
    "gate_up": (24576, 4096),
    "down_proj": (4096, 12288),
}


def _timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    samples.sort()
    return statistics.median(samples), samples[int(0.95 * (len(samples) - 1))]


def _same_output(a, b):
    return bool(torch.equal(a, b))


def _snr(ref: torch.Tensor, out: torch.Tensor) -> float:
    ref = ref.float().flatten()
    out = out.float().flatten()
    noise = (out - ref).pow(2).mean().sqrt().clamp_min(1e-12)
    return float(20 * torch.log10(ref.pow(2).mean().sqrt() / noise))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--measurements-out", required=True)
    parser.add_argument("--capture-dir", default="")
    parser.add_argument("--m-grid", default="")
    parser.add_argument("--phases", default="dgrad,wgrad")
    parser.add_argument("--layers", default="qkv,o_proj,gate_up,down_proj")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--print-signatures", action="store_true")
    args = parser.parse_args()

    from lumen.ops.quantize import flydsl_mxfp4, mxfp4_static_dispatch as sd
    from lumen.ops.quantize.linear import _gemm_mxfp4_aiter, _gemm_mxfp4_flydsl

    torch.cuda.set_device(0)
    torch.manual_seed(20261117)
    rng = torch.Generator(device="cuda").manual_seed(20261117)

    capture = {}
    if args.capture_dir:
        capture = _load_capture_signatures(Path(args.capture_dir))
        if not capture:
            print(f"WARNING: no dgrad/wgrad signatures in {args.capture_dir}", flush=True)

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    layers = [l.strip() for l in args.layers.split(",") if l.strip()]
    m_grid = _parse_csv_ints(args.m_grid)

    identities = sd.runtime_identities()
    impl_hash = hashlib.sha256(
        json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    if args.print_signatures:
        for (phase, op_class), signatures in sorted(capture.items()):
            seen = {}
            for signature in signatures:
                fingerprint = _layout_fingerprint(signature)
                seen.setdefault(fingerprint, signature)
            for fingerprint, signature in seen.items():
                flags = _template_flags(signature)
                print(
                    json.dumps(
                        {
                            "phase": phase,
                            "op_class": op_class,
                            "flags": flags,
                            "a_dtype": signature["a"]["dtype"],
                            "b_dtype": signature["b"]["dtype"],
                            "scale_a_dim": signature["scale_a"]["dim"],
                            "scale_b_dim": signature["scale_b"]["dim"],
                            "scale_a_shape": signature["scale_a"]["shape"],
                            "scale_b_shape": signature["scale_b"]["shape"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        return 0

    measurements = []
    for phase in phases:
        for layer in layers:
            n_out, k_in = LAYERS[layer]
            tensor_id = f"{layer}.weight"
            captured = [
                sig
                for (cap_phase, cap_op), sigs in capture.items()
                if cap_phase == phase and cap_op == layer
                for sig in sigs
            ]
            captured_fingerprints = {
                _layout_fingerprint(sig) for sig in captured
            }
            captured_ms = sorted(
                {
                    int(sig["shape"]["m"]) if phase == "dgrad" else int(sig["shape"]["k"])
                    for sig in captured
                }
            )
            grid = sorted(set(m_grid) | set(captured_ms))
            for value in grid:
                try:
                    if phase == "dgrad":
                        case = build_dgrad_case(layer, value, rng)
                        m, n, k = value, n_out, k_in
                    else:
                        case = build_wgrad_case(layer, value, rng)
                        m, n, k = n_out, k_in, value
                    prep = case["prep"]
                    first = prep()
                    a, b, sa, sb = first
                    flags = {
                        "a_shuffled": _is_shuffled(a),
                        "b_shuffled": _is_shuffled(b),
                        "scale_a_swizzled": _is_swizzled(sa),
                        "scale_b_swizzled": _is_swizzled(sb),
                    }
                    signature = sd.build_signature(
                        phase,
                        tensor_id,
                        a,
                        b,
                        sa,
                        sb,
                        layout_flags=flags,
                        impl_hash=impl_hash,
                    )
                    fingerprint = _layout_fingerprint(signature)
                    if captured_fingerprints and fingerprint not in captured_fingerprints:
                        print(
                            json.dumps(
                                {
                                    "skip": "layout_not_in_capture",
                                    "phase": phase,
                                    "layer": layer,
                                    "M": m,
                                    "built_flags": flags,
                                }
                            ),
                            flush=True,
                        )
                        continue
                    triton_out = _gemm_mxfp4_aiter(*first)
                    torch.cuda.synchronize()
                    triton_ms, triton_p95 = _timed(
                        lambda: _gemm_mxfp4_aiter(*prep()), args.iters, args.warmup
                    )
                    triton_gemm_ms = _timed(
                        lambda: _gemm_mxfp4_aiter(*first), args.iters, args.warmup
                    )[0]
                    record = {
                        "phase": phase,
                        "layer": layer,
                        "tensor_id": tensor_id,
                        "M": m,
                        "N": n,
                        "K": k,
                        "signature_key": sd.canonical_key(signature),
                        "signature": signature,
                        "triton_full_ms": triton_ms,
                        "triton_full_p95_ms": triton_p95,
                        "triton_gemm_ms": triton_gemm_ms,
                        "triton_snr": _snr(case["ref"], triton_out),
                        "flydsl": [],
                    }
                    for config in flydsl_mxfp4.supported_configs(m, n, k):
                        try:
                            fs_out = _gemm_mxfp4_flydsl(config.name, *first)
                            torch.cuda.synchronize()
                            fs_ms, fs_p95 = _timed(
                                lambda c=config.name: _gemm_mxfp4_flydsl(
                                    c, *prep()
                                ),
                                args.iters,
                                args.warmup,
                            )
                            fs_gemm_ms = _timed(
                                lambda c=config.name: _gemm_mxfp4_flydsl(
                                    c, *first
                                ),
                                args.iters,
                                args.warmup,
                            )[0]
                            record["flydsl"].append(
                                {
                                    "config": config.name,
                                    "full_ms": fs_ms,
                                    "full_p95_ms": fs_p95,
                                    "gemm_ms": fs_gemm_ms,
                                    "speedup_full": triton_ms / fs_ms,
                                    "speedup_gemm": triton_gemm_ms / fs_gemm_ms,
                                    "same_output": _same_output(
                                        triton_out, fs_out
                                    ),
                                    "max_abs_vs_triton": float(
                                        (triton_out.float() - fs_out.float())
                                        .abs()
                                        .max()
                                    ),
                                    "snr": _snr(case["ref"], fs_out),
                                }
                            )
                        except Exception as exc:  # pragma: no cover - GPU env
                            record["flydsl"].append(
                                {
                                    "config": config.name,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    measurements.append(record)
                    print(
                        json.dumps(
                            {
                                "phase": phase,
                                "layer": layer,
                                "M": m,
                                "N": n,
                                "K": k,
                                "triton_full_ms": triton_ms,
                                "best": max(
                                    (
                                        f
                                        for f in record["flydsl"]
                                        if "full_ms" in f
                                    ),
                                    key=lambda f: f["speedup_full"],
                                    default=None,
                                ),
                            }
                        ),
                        flush=True,
                    )
                except Exception as exc:  # one bad M must not abort the table
                    print(
                        json.dumps(
                            {
                                "skip": "case_error",
                                "phase": phase,
                                "layer": layer,
                                "value": value,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        ),
                        flush=True,
                    )
                finally:
                    torch.cuda.empty_cache()
    table = _build_table(measurements, identities, args.min_speedup, args.iters)
    Path(args.out).write_text(json.dumps(table, indent=2, sort_keys=True))
    Path(args.measurements_out).write_text(json.dumps(measurements, indent=2))
    print(
        f"wrote {args.out}: exact={len(table['exact'])} bucket={len(table['bucketed'])}",
        flush=True,
    )
    return 0


def _is_shuffled(tensor) -> bool:
    from lumen.ops.quantize.linear import _is_mxfp4_data_shuffled

    return bool(_is_mxfp4_data_shuffled(tensor))


def _is_swizzled(tensor) -> bool:
    from lumen.ops.quantize.linear import _is_mxfp4_scale_swizzled

    return bool(_is_mxfp4_scale_swizzled(tensor))


def _best_valid(record):
    candidates = [
        entry
        for entry in record["flydsl"]
        if "full_ms" in entry and entry.get("same_output")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda entry: entry["speedup_full"])


def _build_table(measurements, identities, min_speedup, iters):
    from lumen.ops.quantize import mxfp4_static_dispatch as sd

    table = {
        "schema": sd.SIGNATURE_SCHEMA,
        "table_version": sd.TABLE_VERSION,
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "generator": "examples/mxfp4/static_dispatch/build_static_dispatch_table.py",
        "prerequisites": identities,
        "padded_m": {
            "helper": "aiter.ops.gemm_op_common.get_padded_m",
            "levels": [0, 1],
        },
        "policy": {
            "min_full_path_speedup": min_speedup,
            "kernel_legal_required": True,
            "bit_identical_required": True,
            "scope": ["dgrad", "wgrad"],
        },
        "exact": {},
        "bucketed": {},
    }

    for record in measurements:
        best = _best_valid(record)
        if best is None or best["speedup_full"] < min_speedup:
            continue
        table["exact"][record["signature_key"]] = {
            "signature": record["signature"],
            "config": best["config"],
            "evidence": {
                "triton_full_ms": record["triton_full_ms"],
                "flydsl_full_ms": best["full_ms"],
                "flydsl_full_p95_ms": best["full_p95_ms"],
                "triton_gemm_ms": record["triton_gemm_ms"],
                "flydsl_gemm_ms": best["gemm_ms"],
                "speedup_full": best["speedup_full"],
                "speedup_gemm": best["speedup_gemm"],
                "iters": iters,
                "same_output": True,
                "source": "full-op-path benchmark",
            },
        }

    # Bucketed entries: one config must win for every measured M that maps to the
    # same padded-M bucket, and must stay legal for all of them.
    groups = defaultdict(list)
    for record in measurements:
        best = _best_valid(record)
        if best is None:
            continue
        signature = record["signature"]
        groups[
            (
                record["phase"],
                record["layer"],
                signature["a"]["dtype"],
                signature["b"]["dtype"],
                signature["a"]["shuffled"],
                signature["b"]["shuffled"],
                signature["scale_a"]["dim"],
                signature["scale_b"]["dim"],
                signature["scale_a"]["dtype"],
                signature["scale_b"]["dtype"],
                signature["scale_a"]["swizzled"],
                signature["scale_b"]["swizzled"],
                record["N"],
                record["K"],
            )
        ].append((record, best))

    for group_key, records in groups.items():
        phase, layer = group_key[0], group_key[1]
        by_level = defaultdict(lambda: defaultdict(list))
        for record, best in records:
            signature = record["signature"]
            real_m = record["M"]
            for level in (0, 1):
                try:
                    padded = sd.get_padded_m(real_m, record["N"], record["K"], level)
                except Exception:
                    continue
                if padded == real_m:
                    continue
                by_level[level][padded].append((record, best))
        for level, buckets in by_level.items():
            for padded, entries in buckets.items():
                if len(entries) < 2:
                    continue
                configs = set()
                for _, best in entries:
                    configs.add(best["config"])
                chosen = None
                for config in configs:
                    values = []
                    legal = True
                    for record, _ in entries:
                        per_record = [
                            entry
                            for entry in record["flydsl"]
                            if entry.get("config") == config
                            and "full_ms" in entry
                            and entry.get("same_output")
                        ]
                        if not per_record:
                            legal = False
                            break
                        values.append(per_record[0]["speedup_full"])
                    if not legal or not values:
                        continue
                    if min(values) < min_speedup:
                        continue
                    if chosen is None or min(values) > chosen[0]:
                        chosen = (min(values), config, values)
                if chosen is None:
                    continue
                signature = sd.bucket_signature(
                    entries[0][0]["signature"], int(padded)
                )
                key = sd.canonical_key(signature)
                table["bucketed"][key] = {
                    "signature": signature,
                    "config": chosen[1],
                    "bucket_level": level,
                    "m_min": min(record["M"] for record, _ in entries),
                    "m_max": max(record["M"] for record, _ in entries),
                    "evidence": {
                        "min_speedup_full": chosen[0],
                        "per_m_speedup": {
                            str(record["M"]): speedup
                            for (record, _), speedup in zip(entries, chosen[2])
                        },
                        "source": "full-op-path benchmark, bucket-min policy",
                    },
                }
    return table


if __name__ == "__main__":
    raise SystemExit(main())
