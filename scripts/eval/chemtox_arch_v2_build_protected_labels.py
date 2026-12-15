#!/usr/bin/env python
"""Materialise ``protected_labels_v2.parquet`` for the arch-v2 looks — the one missing piece.

**There was no script for this.** `arch_v2_guard.build_protected_labels` is a guard *function* and
nothing called it, which is why `$DATA/processed/chemtox_arch_v2/protected_labels_v2.parquet` does
not exist and the three descriptive looks cannot start. This is that caller, so the step happens
from a script file under `scripts/` as rule A7 requires.

**The lead must do three things first**, and this script cannot substitute for any of them — it
calls `guard.freeze_sha(block)`, which refuses without all three:

1. **The FREEZE file**, per block, at `$RUNS/chemtox/arch_v2/<block>/FREEZE`
   (`guard.freeze_path(block)`). Lead-written; no candidate-written file substitutes for it (B1).
2. **The 0444 freeze record**, `docs/preregistration/chemtox_arch_v2_freeze_shas.json`, shaped
   ``{"blocks": {"T1_test": {"freeze_sha256": "<64 hex>"}, "T6a_test": {...}, "T6b_test": {...}}}``.
   It does not exist yet.
3. **A registry row per block**, experiment ``chemtox/prereg_snapshot``, with
   ``extra.written_by == "lead"``, ``extra.block == "<block>"`` and a 64-character
   ``extra.freeze_sha256`` equal to the value in (2). This is the second, independent source of the
   FREEZE hash under C-1, and `freeze_sha` refuses if the two disagree.

Then, for one block (the artefact covers all three):

    python -B scripts/eval/chemtox_arch_v2_build_protected_labels.py --block T1_test

What it writes: `protected_labels_v2.parquet`, 0444, two columns (`result_id`,
`log10_conc_mol_L`) for the sealed rows of **all three** blocks, sorted by `result_id`, plus the
write-once marker `$RUNS/chemtox/arch_v2/PROTECTED_LABELS.json` recording its sha256 and row count.
Write-once: a pre-existing artefact the guard did not write is refused (G-6).

**Afterwards the lead re-pins** the `data` entry for `protected_labels_v2.parquet` in
`chemtox_arch_v2_pins.json` from `null` to the built sha256. That null is the only one
`verify_freeze` tolerates.

This script reads label values, so it is run **only** at the freeze and never before. It prints the
sha256 and the row count; it prints no label value and computes no statistic from them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core.runlog import TrainingRun                             # noqa: E402
from sentinel.models.chemtox import arch_v2_guard as G                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block", required=True, choices=["T1_test", "T6a_test", "T6b_test"],
                   help="the block whose FREEZE authorises the build; the artefact covers all three")
    ap.add_argument("--check-only", action="store_true",
                    help="report what the lead still owes and exit without building")
    args = ap.parse_args()

    if args.check_only:
        out = {"block": args.block}
        for name, fn in (("freeze_file", lambda: str(G.freeze_path(args.block))),
                         ("freeze_record", lambda: str(G.freeze_record_path())),
                         ("labels_path", lambda: str(G.LABELS_PATH)),
                         ("labels_marker", lambda: str(G.LABELS_MARKER))):
            out[name] = fn()
        out["freeze_file_exists"] = Path(G.freeze_path(args.block)).is_file()
        out["freeze_record_exists"] = G.freeze_record_path().is_file()
        out["labels_exist"] = Path(G.LABELS_PATH).is_file()
        try:
            out["lead_recorded_freeze_sha"] = G.lead_recorded_freeze_sha(args.block)
        except Exception as exc:                                   # noqa: BLE001
            out["lead_recorded_freeze_sha"] = f"REFUSED: {type(exc).__name__}: {exc}"
        print(json.dumps(out, indent=1))
        return 0

    with TrainingRun(workstream="chemtox", experiment="chemtox_arch_v2_protected_labels",
                     config={"block": args.block},
                     plan_ref="docs/preregistration/chemtox_arch_v2_lead_rulings.md") as run:
        path = G.build_protected_labels(block=args.block)
        rec = json.loads(Path(G.LABELS_MARKER).read_text())
        run.metric("protected_label_rows", float(rec["rows"]))
        run.note(f"built {path} sha256 {rec['sha256']} rows {rec['rows']} "
                 f"for block {args.block}; artefact covers all three blocks")
        print(json.dumps({"path": str(path), "sha256": rec["sha256"], "rows": rec["rows"],
                          "next": "the lead re-pins the labels entry in "
                                  "chemtox_arch_v2_pins.json from null to this sha256"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
