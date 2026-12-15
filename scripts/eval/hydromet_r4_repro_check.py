#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4: does the round-4 GBM code path (``scripts/train/hydromet_r4_pigbm.py --arm x_abl_repro``) reproduce
round-3 G1c? (amendment §4 X-ABL = G1c; §5 Stage K seed-0 refit tolerance 1e-3 degC, re-check F-3.)

    python -B scripts/eval/hydromet_r4_repro_check.py --fold R3_midwest_greatlakes [--register]

Compares, on every finite cell of the fold's scored sites (no label is read):
* ``tw`` against round-3 G1c's K2 input ``loro/g1c/<fold>/s0/pred_scored.npz`` (selected ``direct_1000``);
* ``d7`` against the same file (selected ``derived_1000_0.25``).
PASS iff max |delta| <= 1e-3 degC on both and the finite-cell masks are identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

TOL = 1e-3


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--supersedes", default=None, help="row id of an earlier, wrong row of this check")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__)])
    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    want = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    p3 = r3 / "loro" / "g1c" / a.fold / "s0" / "pred_scored.npz"
    if _sha(p3) != want[("g1c", a.fold)]:
        raise SystemExit("round-3 G1c file differs from the K2 manifest")
    p4 = paths.RUNS_ROOT / "hydromet" / "round4" / "loro" / "x_abl_repro" / a.fold / "s0" / "pred_scored.npz"
    z3, z4 = np.load(p3), np.load(p4)
    if list(z3["sites"]) != list(z4["sites"]):
        raise SystemExit("site order differs")
    res = {}
    for k in ("tw", "d7"):
        x3, x4 = z3[k].astype("float64"), z4[k].astype("float64")
        f3, f4 = np.isfinite(x3), np.isfinite(x4)
        both = f3 & f4
        res[k] = {"masks_equal": bool(np.array_equal(f3, f4)), "n_both": int(both.sum()),
                  "n_only_r3": int((f3 & ~f4).sum()), "n_only_r4": int((f4 & ~f3).sum()),
                  "max_abs_diff": float(np.max(np.abs(x3[both] - x4[both]))) if both.any() else None}
    ok = all(v["masks_equal"] and v["max_abs_diff"] is not None and v["max_abs_diff"] <= TOL for v in res.values())
    out = {"fold": a.fold, "tolerance_degC": TOL, "pass": ok, "per_key": res, "r3_sha256": _sha(p3),
           "r4_sha256": _sha(p4), "pre_review": True, "code_pin_entry_sha256": entry_sha,
           "code_pin_entry_row": entry_row}
    print(json.dumps(out, indent=1))
    if a.register:
        from sentinel.core.registry import log_result

        rec = p4.parent / ("repro_check.json" if not a.supersedes else f"repro_check_supersedes_{a.supersedes}.json")
        rec.write_text(json.dumps(out, indent=1))
        log_result(workstream="M6-hydromet", experiment="M6R4/repro", model=f"x_abl_repro.{a.fold}_s0",
                   metric="max_abs_diff_degC",
                   value=float(max(np.inf if v["max_abs_diff"] is None else v["max_abs_diff"] for v in res.values())),
                   supersedes=a.supersedes,
                   split=f"LORO-dev fold {a.fold}, scored sites, every finite cell (no label read)",
                   artifacts=[str(rec)], notes=f"round-4 GBM path vs round-3 G1c: {'PASS' if ok else 'FAIL'} at {TOL}",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "record_sha256": _sha(rec), "pass": ok, "per_key": res})
    return 0


if __name__ == "__main__":
    sys.exit(main())
