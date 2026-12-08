#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Validates one fold's GBM candidate files (low finding of the second v7 review, 2026-12-08). A fit stopped by the
load rule could leave a truncated ``.npz``, or an ``.npz`` without its ``.json``. The pinned runner skips a candidate
whose ``.npz`` exists, so such a pair would only fail later, at selection.

    python -B scripts/eval/hydromet_r3_cand_validate.py --variant g2c --fold R2_southeast [--fix]

A candidate is valid when:
- its ``.npz`` loads, and holds ``sites``, ``tw``, ``d7``, ``do_mean`` and ``do_min`` of one shape;
- its ``.json`` parses.

With ``--fix``, an invalid pair is removed, so the runner refits it on resume. Exit 1 if an invalid pair remains.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["g1c", "g2c", "g1c_ta"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths

    d = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / a.variant / a.fold / "s0" / "cand"
    bad = []
    for npz in sorted(d.glob("*.npz")):
        js = npz.with_suffix(".json")
        why = None
        try:
            z = np.load(npz)
            shapes = {z[k].shape for k in ("tw", "d7", "do_mean", "do_min")}
            if len(shapes) != 1 or len(z["sites"]) != next(iter(shapes))[0]:
                why = f"inconsistent shapes {shapes}"
        except Exception as e:          # noqa: BLE001 - any failure to read means the file is unusable
            why = f"npz unreadable: {type(e).__name__}"
        if why is None:
            try:
                json.loads(js.read_text())
            except Exception as e:      # noqa: BLE001
                why = f"json missing or unreadable: {type(e).__name__}"
        if why:
            bad.append((npz.name, why))
            if a.fix:
                npz.unlink(missing_ok=True)
                js.unlink(missing_ok=True)
    for n, why in bad:
        print(f"[cand_validate] {a.variant} {a.fold} {n}: {why}" + (" -> removed" if a.fix else ""))
    print(f"[cand_validate] {a.variant} {a.fold}: {len(list(d.glob('*.npz')))} valid candidate files remain")
    return 1 if (bad and not a.fix) else 0


if __name__ == "__main__":
    sys.exit(main())
