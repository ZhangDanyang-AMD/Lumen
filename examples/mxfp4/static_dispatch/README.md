# MXFP4 FlyDSL static dispatch

Versioned per-shape FlyDSL GEMM dispatch for the RL MXFP4 training path.

## Why

The online autotuner measures candidates inside the training hot path.  In the
5-step RL experiment the same `(M, N, K)` reappeared with different operand
layouts, producing 6,447 `cached backend ... not legal` re-measurements and a
step-3 actor-update timeout.  This package replaces that with an offline-built,
versioned table: exact signature first, AITER `get_padded_m` bucket second, and
an explicit plain-Triton fallback otherwise.  Nothing here runs autotune.

## Files

| File | Purpose |
|---|---|
| `lumen/ops/quantize/mxfp4_static_dispatch.py` | runtime: signature, version gate, lookup, audit log |
| `lumen/ops/quantize/mxfp4_static_dispatch_table.json` | versioned table (generated; not checked in until validated) |
| `examples/mxfp4/static_dispatch/build_static_dispatch_table.py` | offline full-op-path benchmark + table builder |
| `examples/mxfp4/static_dispatch/verify_static_dispatch_table.py` | structure/coverage/negative-case verification |
| `examples/mxfp4/static_dispatch/make_empty_table.py` | valid empty table for the capture run |
| `tests/ops/test_mxfp4_static_dispatch.py` | pure signature/table semantics |

## Runtime contract

Enable on the training command line:

```
LUMEN_MXFP4_FLYDSL=1
LUMEN_MXFP4_AUTOTUNE=0
LUMEN_MXFP4_STATIC_DISPATCH=1
LUMEN_MXFP4_STATIC_DISPATCH_TABLE=/path/to/mxfp4_static_dispatch_table.json
LUMEN_MXFP4_STATIC_DISPATCH_LOG_DIR=/path/to/audit          # per-rank JSONL + summary
LUMEN_MXFP4_STATIC_DISPATCH_LOG_SIGNATURE=1                 # capture runs only
```

Only `dgrad` and `wgrad` are in scope.  Forward, rollout-length alignment,
`torch.compile` and CUDA Graphs are deliberately untouched.

The dispatch path never calls `_mxfp4_resolve_backend`, so a miss cannot fall
into Lumen's implicit static fallback (which would be a slow FlyDSL config when
`LUMEN_MXFP4_FLYDSL=1`).  A miss, an illegal configuration, an operand-layout
mismatch, or a table/version mismatch executes `_gemm_mxfp4_aiter` (plain
Triton) and is recorded with a reason.

### Table version gate

The table is rejected as a whole unless all of these match the live runtime:
`arch`, `torch`, `lumen_version`, `flydsl_runtime`, AITER file hashes,
the MXFP4 config-table identity, the static-dispatch module hash and
`lumen/ops/quantize/linear.py` hash.  This is what makes a stale table fall
back instead of silently dispatching a different kernel.

### Bucket lookup

Exact `(phase, op_class, M, N, K, packed/scale layout, strides, dtypes, block
size)` first.  On a miss, `aiter.ops.gemm_op_common.get_padded_m(M, N, K, level)`
is used for levels 0 then 1; the table stores bucket entries only for M ranges
actually measured and only for configurations legal for every M in the range.
The kernel always receives the real M and masks its own edge; no activation is
copied or padded.

## Offline workflow

1. **Capture** (one 1-step run, empty table):
   `make_empty_table.py` → run training with `LUMEN_MXFP4_STATIC_DISPATCH_LOG_SIGNATURE=1`.
   That produces exact operand-layout signatures from the real dispatch path.
2. **Build**:
   `build_static_dispatch_table.py --capture-dir <capture> --m-grid <real M list> --out ...`
   Every entry is backed by a full-op-path (prep + GEMM) benchmark; entries
   require bit-identical output and a full-path speedup ≥ 3 % over plain Triton.
3. **Verify**:
   `verify_static_dispatch_table.py --table ... --capture-dir ... --out ...`
   Checks key hashes, prerequisites, config legality, coverage (exact/padded/
   plain per rank) and negative cases (version/layout/unknown/illegal).
4. **Gate**: 5-step RL run with the final table; compare KL (≤1e-4) and step
   time with the same Triton baseline.  If there is no repeatable total
   step-time improvement, keep the baseline.
