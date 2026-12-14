#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Is K2 ready? Version 3: version 2 (lead ruling M3 (row ``4e18950ca118``, 2026-12-08). Read-only: exit 0 when every
condition holds, 1 otherwise, printing each.

    python -B scripts/eval/hydromet_r3_k2_ready_v3.py

1. Every condition of the pinned ``scripts/eval/hydromet_r3_k2_ready.py``, run unchanged: the lead's stamps, Pc-Q,
   C1-B, the GBM selections, all inputs present, and K2 not yet run.
2. **The manifest.**
   - Exactly one current ``hydromet_round3/k2_input_manifest`` row, with value 0 and ``all_ok`` true.
   - It was verified under the entry K2 verifies, so the lead's stamp of that entry (condition 1) covers it.
   - Its record has the recorded sha256.
3. **Every K2 input equals the manifest** (``k2_manifest.verify``): one differing byte refuses.
The selection guard matches the stem ``hydromet_r3_gbm_select``, so it sees ``gbm_select.py`` and ``gbm_select_v2.py``
(name-match fix, lead's stamp of v11 and v12). 
"""

from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

PINNED_READY = "scripts/eval/hydromet_r3_k2_ready.py"


def _running(name: str) -> bool:
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if name in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"):
                    return True
            except OSError:
                pass
    return False


def main() -> int:
    from sentinel.core import paths
    from sentinel.core.registry import read_registry
    from sentinel.hydromet_sota.r3 import k2_manifest as KM
    from sentinel.hydromet_sota.r3 import pins as PINS

    spec = importlib.util.spec_from_file_location("hydromet_r3_k2_ready", paths.REPO_ROOT / PINNED_READY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc1 = mod.main()
    print(buf.getvalue().rstrip())
    try:
        k2_sha, _, _ = PINS.verify_entry(None)
        probs = KM.gate_problems(read_registry(), paths.RUNS_ROOT / "hydromet" / "round3" / "loro", k2_sha)
    except SystemExit as e:
        probs = [f"the entry K2 would verify does not verify: {e}"]
    print(f"{'OK ' if not probs else 'NO '} 8 K2 inputs equal the manifest: {probs[:6]}")
    sel = _running("hydromet_r3_gbm_select")                # .py and _v2.py: the pinned check sees only .py
    print(f"{'OK ' if not sel else 'NO '} 9 no GBM selection (v1 or v2) is running")
    return 0 if (rc1 == 0 and not probs and not sel) else 1


if __name__ == "__main__":
    sys.exit(main())
