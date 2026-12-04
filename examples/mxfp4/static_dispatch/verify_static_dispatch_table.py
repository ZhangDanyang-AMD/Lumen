#!/usr/bin/env python3
"""Verify a built MXFP4 static dispatch table without training.

Checks:
  1. table structure: every stored signature re-hashes to its key, prerequisites
     match the live runtime, and every configuration is legal for its shape;
  2. coverage replay over signatures captured from a real training run:
     exact hits / padded-M hits / explicit plain fallbacks per rank, phase and
     op class;
  3. negative cases: version mismatch, layout mismatch, unknown shape and an
     illegal configuration must all fall back to plain Triton with a reason.

Run inside the GPU container (FlyDSL availability is part of the identity):

    LUMEN_MXFP4_FLYDSL=1 LUMEN_MXFP4_AUTOTUNE=0 LUMEN_MXFP4_STATIC_DISPATCH=1 \
    python examples/mxfp4/static_dispatch/verify_static_dispatch_table.py \
        --table lumen/ops/quantize/mxfp4_static_dispatch_table.json \
        --capture-dir /dev/shm/.../static-dispatch-capture \
        --out /dev/shm/.../static-dispatch-verification.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path


def _load_capture(capture_dir: Path):
    records = []
    for path in sorted(capture_dir.glob("*.jsonl")):
        for line in path.read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record.get("signature"), dict):
                records.append(record)
    return records


def _structure_checks(sd, table):
    problems = []
    exact = table.get("exact", {})
    for key, entry in exact.items():
        signature = entry["signature"]
        if sd.canonical_key(signature) != key:
            problems.append(f"exact key mismatch {key[:12]}")
        config = entry["config"]
        m = signature["shape"]["m"]
        n = signature["shape"]["n"]
        k = signature["shape"]["k"]
        if not sd._config_legal(config, m, n, k):
            problems.append(f"exact config {config} illegal for {(m, n, k)}")
    bucketed = table.get("bucketed", {})
    for key, entry in bucketed.items():
        signature = entry["signature"]
        if sd.canonical_key(signature) != key:
            problems.append(f"bucket key mismatch {key[:12]}")
        config = entry["config"]
        padded = signature["shape"]["m"]
        n = signature["shape"]["n"]
        k = signature["shape"]["k"]
        low = int(entry.get("m_min", padded))
        high = int(entry.get("m_max", padded))
        for sample in {low, high, padded}:
            if not sd._config_legal(config, sample, n, k):
                problems.append(f"bucket config {config} illegal for {(sample, n, k)}")
    current = sd.runtime_identities()
    for name, value in table.get("prerequisites", {}).items():
        if current.get(name) != value:
            problems.append(f"prerequisite {name} does not match live runtime")
    return problems


def _coverage(sd, records):
    counts = Counter()
    details = []
    for record in records:
        signature = record["signature"]
        decision = sd.lookup_signature(signature)
        rank = record.get("rank")
        phase = signature.get("phase")
        op_class = signature.get("op_class")
        counts[(rank, phase, op_class, decision.kind, decision.reason)] += 1
        details.append(
            {
                "rank": rank,
                "phase": phase,
                "op_class": op_class,
                "M": signature["shape"]["m"],
                "N": signature["shape"]["n"],
                "K": signature["shape"]["k"],
                "kind": decision.kind,
                "reason": decision.reason,
                "config": decision.config,
                "matched_m": decision.matched_m,
            }
        )
    return counts, details


def _with_table(sd, table_path: Path, mutate=None):
    sd.reset_state_for_tests()
    if mutate is not None:
        payload = json.loads(table_path.read_text())
        mutate(payload)
        temp = Path(str(table_path) + f".tmp-{os.getpid()}")
        temp.write_text(json.dumps(payload))
        os.environ["LUMEN_MXFP4_STATIC_DISPATCH_TABLE"] = str(temp)
        return temp
    os.environ["LUMEN_MXFP4_STATIC_DISPATCH_TABLE"] = str(table_path)
    return None


def _signature_with_m(signature, real_m: int):
    """Rebuild a real-M signature from a stored (possibly padded) one."""
    signature = copy.deepcopy(signature)
    previous = int(signature["shape"]["m"])
    signature["shape"]["m"] = int(real_m)

    def repl(value):
        if value == previous:
            return int(real_m)
        if previous and previous % 32 == 0 and value == previous // 32:
            return int(real_m) // 32
        return value

    for name in ("a", "scale_a"):
        for field in ("shape", "stride"):
            if field in signature[name]:
                signature[name][field] = [repl(v) for v in signature[name][field]]
    return signature


def _real_shape_coverage(sd, grid, layers):
    """Look up real dynamic M values through the real operand construction."""
    import importlib.util
    import sys

    from lumen.ops.quantize.linear import (
        _is_mxfp4_data_shuffled,
        _is_mxfp4_scale_swizzled,
    )

    builder_path = Path(__file__).with_name("build_static_dispatch_table.py")
    spec = importlib.util.spec_from_file_location(
        "static_dispatch_builder", builder_path
    )
    builder = importlib.util.module_from_spec(spec)
    sys.modules["static_dispatch_builder"] = builder
    spec.loader.exec_module(builder)

    import torch

    counts = Counter()
    misses = []
    for phase in ("dgrad", "wgrad"):
        for layer in layers:
            n_out, k_in = builder.LAYERS[layer]
            for value in grid:
                try:
                    if phase == "dgrad":
                        case = builder.build_dgrad_case(layer, value, None)
                        m, n, k = value, n_out, k_in
                    else:
                        case = builder.build_wgrad_case(layer, value, None)
                        m, n, k = n_out, k_in, value
                    a, b, sa, sb = case["args"]
                    flags = {
                        "a_shuffled": bool(_is_mxfp4_data_shuffled(a)),
                        "b_shuffled": bool(_is_mxfp4_data_shuffled(b)),
                        "scale_a_swizzled": bool(_is_mxfp4_scale_swizzled(sa)),
                        "scale_b_swizzled": bool(_is_mxfp4_scale_swizzled(sb)),
                    }
                    signature = sd.build_signature(
                        phase, f"{layer}.weight", a, b, sa, sb, layout_flags=flags
                    )
                    decision = sd.lookup_signature(signature)
                    counts[(phase, layer, decision.kind, decision.reason)] += 1
                    if decision.kind == "plain":
                        misses.append(
                            {
                                "phase": phase,
                                "layer": layer,
                                "M_or_tokens": value,
                                "reason": decision.reason,
                                "flags": flags,
                            }
                        )
                    del case, a, b, sa, sb
                except Exception as exc:
                    counts[(phase, layer, "construct_error", type(exc).__name__)] += 1
                    misses.append(
                        {
                            "phase": phase,
                            "layer": layer,
                            "M_or_tokens": value,
                            "reason": f"construct_error:{type(exc).__name__}",
                        }
                    )
                finally:
                    torch.cuda.empty_cache()
    return counts, misses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True)
    parser.add_argument("--capture-dir", default="")
    parser.add_argument("--real-m-grid", default="")
    parser.add_argument("--real-layers", default="qkv,o_proj,gate_up,down_proj")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from lumen.ops.quantize import mxfp4_static_dispatch as sd

    table_path = Path(args.table).resolve()
    temp_paths = []
    report = {"table": str(table_path)}
    try:
        _with_table(sd, table_path)
        sd.reset_state_for_tests()
        state = sd.state()
        report["state"] = state
        if not state["usable"]:
            report["error"] = f"table unusable: {state['reason']}"
            Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True))
            print(json.dumps(report, indent=2, sort_keys=True))
            return 2

        table = json.loads(table_path.read_text())
        report["structure_problems"] = _structure_checks(sd, table)

        if args.capture_dir:
            records = _load_capture(Path(args.capture_dir))
            counts, details = _coverage(sd, records)
            report["coverage_records"] = len(records)
            report["coverage"] = {
                str(key): value for key, value in sorted(counts.items(), key=str)
            }
            report["coverage_details"] = details

        if args.real_m_grid:
            grid = [int(x) for x in args.real_m_grid.split(",") if x.strip()]
            layers = [x.strip() for x in args.real_layers.split(",") if x.strip()]
            counts, misses = _real_shape_coverage(sd, grid, layers)
            report["real_shape_coverage"] = {
                str(key): value for key, value in sorted(counts.items(), key=str)
            }
            report["real_shape_misses"] = misses

        # ---- negative / edge cases -------------------------------------
        checks = {}

        # 1) version mismatch must disable the whole table
        temp = _with_table(
            sd,
            table_path,
            lambda payload: payload["prerequisites"].__setitem__(
                "flydsl_runtime", "0.0.0-broken"
            ),
        )
        temp_paths.append(temp)
        sd.reset_state_for_tests()
        checks["version_mismatch"] = sd.state()
        base_table = json.loads(table_path.read_text())
        if table.get("exact"):
            sample_key = sorted(table["exact"])[0]
            sample_signature = table["exact"][sample_key]["signature"]
            _with_table(sd, table_path)
            sd.reset_state_for_tests()
            exact_decision = sd.lookup_signature(sample_signature)
            checks["exact_sample"] = exact_decision._asdict()

            # 2) padded-M hit: use a real M inside a stored bucket's measured
            # range, rebuilt from the bucket signature (only M-derived dims move).
            buckets = table.get("bucketed", {})
            if buckets:
                selected = None
                for bucket_key in sorted(buckets):
                    bucket = buckets[bucket_key]
                    bucket_signature = bucket["signature"]
                    padded = int(bucket_signature["shape"]["m"])
                    low = int(bucket.get("m_min", padded))
                    high = int(bucket.get("m_max", padded))
                    for real_m in range(low, high + 1, 32):
                        if real_m == padded:
                            continue
                        alt_signature = _signature_with_m(
                            bucket_signature, real_m
                        )
                        decision = sd.lookup_signature(alt_signature)
                        if decision.kind == "padded":
                            selected = {
                                "bucket_level": bucket.get("bucket_level"),
                                "real_m": real_m,
                                "padded_m": padded,
                                "range": [low, high],
                                "decision": decision._asdict(),
                            }
                            break
                    if selected is not None:
                        break
                checks["padded_bucket_key_m"] = {
                    key: selected[key]
                    for key in ("bucket_level", "real_m", "padded_m", "range")
                } if selected else None
                checks["padded_lookup"] = selected["decision"] if selected else {
                    "kind": "plain", "reason": "no_padded_candidate"}


            # 3) layout mismatch: change a stride and a dtype
            layout_signature = copy.deepcopy(sample_signature)
            layout_signature["a"]["stride"] = [
                value + 1 for value in layout_signature["a"]["stride"]
            ]
            checks["layout_mismatch"] = sd.lookup_signature(layout_signature)._asdict()

            # 4) unknown shape: beyond the measured M range
            unknown_signature = copy.deepcopy(sample_signature)
            unknown_signature["shape"]["m"] = 9000
            unknown_signature["a"]["shape"][0] = 9000
            checks["unknown_shape"] = sd.lookup_signature(unknown_signature)._asdict()

            # 5) illegal configuration for the real M must fall back
            def _break_config(payload):
                payload["exact"][sample_key]["config"] = "flydsl_not_a_real_config"

            temp2 = _with_table(sd, table_path, _break_config)
            temp_paths.append(temp2)
            sd.reset_state_for_tests()
            # The re-written table has new prerequisites untouched; the key is
            # still the sample signature, so lookup hits the tampered config.
            checks["illegal_config"] = sd.lookup_signature(sample_signature)._asdict()
        report["edge_cases"] = checks
    finally:
        for path in temp_paths:
            try:
                path.unlink()
            except OSError:
                pass

    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True))
    summary = {
        "usable": report.get("state", {}).get("usable"),
        "reason": report.get("state", {}).get("reason"),
        "exact_entries": report.get("state", {}).get("exact_entries"),
        "bucketed_entries": report.get("state", {}).get("bucketed_entries"),
        "structure_problems": report.get("structure_problems"),
        "coverage_records": report.get("coverage_records"),
        "real_shape_coverage": report.get("real_shape_coverage"),
        "real_shape_misses": len(report.get("real_shape_misses", [])),
        "edge_kinds": {
            name: value.get("kind")
            for name, value in report.get("edge_cases", {}).items()
            if isinstance(value, dict) and "kind" in value
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not report.get("structure_problems") else 1


if __name__ == "__main__":
    raise SystemExit(main())
