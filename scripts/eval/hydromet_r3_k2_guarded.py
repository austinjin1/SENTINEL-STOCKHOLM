#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Runs gate K2 as stamped, behind the input manifest (lead ruling M3, row ``4e18950ca118``, 2026-12-08).

    python -B scripts/eval/hydromet_r3_k2_guarded.py [--register]

**Before K2.** It verifies the entry, which must pin this script, ``r3/k2_manifest.py`` and the pinned K2 scorer.
It then checks ``k2_manifest.gate_problems``:
- exactly one current manifest row, value 0, ``all_ok``, verified under the entry K2 verifies, record intact;
- every one of the 54 inputs equal to the manifest.
On any problem it refuses, and K2 does not run.

**K2.** It runs the pinned ``scripts/eval/hydromet_r3_k2.py`` unchanged. Its own pin check, input checks, scoring
and rows all apply.

**After K2.** It verifies the 54 inputs against the manifest again, which covers the window while K2 loads its data.
If any input changed during the run, it says so loudly and exits 3. K2's rows would then have to be superseded.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

MODULE = "sentinel/hydromet_sota/r3/k2_manifest.py"
K2 = "scripts/eval/hydromet_r3_k2.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import read_registry
    from sentinel.hydromet_sota.r3 import k2_manifest as KM
    from sentinel.hydromet_sota.r3 import pins as PINS

    k2_sha, _, k2_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__), MODULE, K2])
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    probs = KM.gate_problems(read_registry(), loro, k2_sha)
    if probs:
        raise SystemExit(f"K2 refused by the input manifest (ruling M3): {probs[:8]}")
    print(f"[k2_guarded] manifest gate passed (entry row {k2_row}); running {K2}", flush=True)
    spec = importlib.util.spec_from_file_location("hydromet_r3_k2", paths.REPO_ROOT / K2)
    k2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k2)
    sys.argv = [str(paths.REPO_ROOT / K2)] + (["--register"] if a.register else [])
    rc = k2.main()
    rows = read_registry()
    man_row = [r for r in rows if r.get("experiment") == "hydromet_round3/k2_input_manifest"
               and r["id"] not in {x.get("supersedes") for x in rows if x.get("supersedes")}][0]
    after = KM.verify(json.loads(open(man_row["artifacts"][0]).read()), loro)
    if after:
        print(f"[k2_guarded] ALARM: K2 inputs changed during the K2 run: {after[:8]}", flush=True)
        return 3
    print("[k2_guarded] after K2: all 54 inputs still equal the manifest", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
