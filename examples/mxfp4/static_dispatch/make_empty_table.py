#!/usr/bin/env python3
"""Write an empty but *valid* static dispatch table (capture-run prerequisite).

The alignment preflight only admits ``LUMEN_MXFP4_STATIC_DISPATCH=1`` when the
table is usable.  A capture run needs the dispatch path active while the table
has no entries yet, so this helper writes a table with the live prerequisites
and empty ``exact``/``bucketed`` maps.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from lumen.ops.quantize import mxfp4_static_dispatch as sd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    identities = sd.runtime_identities()
    table = {
        "schema": sd.SIGNATURE_SCHEMA,
        "table_version": sd.TABLE_VERSION,
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "generator": "examples/mxfp4/static_dispatch/make_empty_table.py (capture)",
        "prerequisites": identities,
        "padded_m": {
            "helper": "aiter.ops.gemm_op_common.get_padded_m",
            "levels": [0, 1],
        },
        "policy": {
            "min_full_path_speedup": None,
            "kernel_legal_required": True,
            "bit_identical_required": True,
            "scope": ["dgrad", "wgrad"],
        },
        "exact": {},
        "bucketed": {},
        "impl_hash": hashlib.sha256(
            json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    Path(args.out).write_text(json.dumps(table, indent=2, sort_keys=True))
    print(
        json.dumps(
            {"out": args.out, "impl_hash": table["impl_hash"], "entries": 0},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
