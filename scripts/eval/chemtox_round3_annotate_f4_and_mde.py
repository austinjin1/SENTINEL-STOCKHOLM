#!/usr/bin/env python
"""Annotation rows for the F4 determination and the erratum-02 §4 MDE defect. **Annotate, never
rewrite**: no existing row is touched and no value is rescored.

Two rulings require a row that a reader of the affected rows must find:

* **Lead determination 2026-12-16 clause 14** (stamp ``aa9f4ebced91``): the live
  ``parity_gate`` reports are **vacuous certifications** — every one carries
  ``assert_parity_checked: []`` and six singleton target-construction groups, because the
  production call site made the three comparisons tautological and the grouping key was finer than
  the thing it grouped. *"No claim, label, gate decision or FREEZE may cite ``parity_gate`` as
  evidence that parity held."* The rows stay as pre-review development rows; nothing is withdrawn,
  because no value in them depends on the gate.
* **Erratum 02 §4** (row ``0f1da0221289``): the rows carrying ``block_mde_icc1_realised`` hold
  **0.0479 / 0.0489**, which are the *equal-k* figures re-issue 03 withdrew. The realised figures
  are 0.0480 / 0.0491. *"The defect is not the 0.0001: it is that a key named ``realised`` carries
  the figure that was withdrawn."* No verdict moves — the kill-rule-2 effects run −0.0994 to
  −0.3164, two to six times the MDE either way.

Counts are **measured from the live registry at run time**, never hard-coded: a stale figure in an
annotation is the defect this annotation is about.

**Not run by the implementer.** Code-pin 07 is PRE-REVIEW and the staged fix is not installed; the
lead runs this when installing.

    python -B scripts/eval/chemtox_round3_annotate_f4_and_mde.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sentinel.core import paths, registry                                # noqa: E402
from sentinel.core.runlog import TrainingRun                             # noqa: E402

DETERMINATION = ("docs/preregistration/"
                 "chemtox_round3_lead_determination_f4_parity_20261216.md")
ERRATUM = ("docs/preregistration/"
           "chemtox_round3_lead_ruling_reissue03_20261215_erratum02.md")

F4_NOTE = (
    "ANNOTATION, not a correction (lead determination 2026-12-16, stamp aa9f4ebced91, clause 14). "
    "Every chemtox round-3 registry row whose extra.parity_gate carries "
    "'assert_parity_checked': [] records a VACUOUS parity certification. The pinned "
    "arch_v2_arms.assert_parity was never called in production: the gate grouped arms by their "
    "DECLARED target-construction string, which put A2, A3 and A4 in three singleton groups "
    "although all three provably consume identical observations in all six folds, so no group "
    "ever reached the two parity-bound members the pinned check requires. The production call site "
    "also handed every arm the same frame, block, embedding columns and row_cap=None, and plan_arm "
    "called H.feature_columns_for with a LITERAL rather than the arm, so the row-id, column and cap "
    "diffs could not populate. The certifications are VACUOUS, NOT FALSE. These rows STAND as "
    "pre-review development rows and nothing is rescored or withdrawn, because no value in them "
    "depends on the gate. NO claim, label, gate decision or FREEZE may cite parity_gate as evidence "
    "that parity held on these folds. F4 is re-opened and re-specified; see the determination.")

MDE_NOTE = (
    "ANNOTATION, not a correction (erratum 02 §4, row 0f1da0221289). Rows carrying "
    "extra.block_mde_icc1_realised hold the WITHDRAWN equal-k figure (0.0479 for T7x, 0.0489 for "
    "T8x) under a key named 'realised'. The realised figures are 0.0480 and 0.0491 and are "
    "recorded in BLOCKS_X_DECLARED.json beside the withdrawn pair, which that file keeps under the "
    "honest key mde_icc1_as_stamped_equal_k. The defect is the key NAME carrying a superseded "
    "value, not the 0.0001: a reader querying these rows for the realised MDE was served the "
    "superseded one. NO verdict moves and nothing is rescored — the kill-rule-2 effects run -0.0994 "
    "to -0.3164, two to six times the MDE either way, and that determination quoted 0.0480/0.0491 "
    "correctly. The constant is replaced by a read of BLOCKS_X_DECLARED.json in the runner; these "
    "rows are ANNOTATED, not rewritten.")


def _scan() -> dict:
    """Count the affected live rows. Measured, not asserted."""
    vacuous: dict[str, int] = {}
    mde: dict[str, int] = {}
    mde_values: dict[str, set] = {}
    with Path(paths.REGISTRY_PATH).open() as fh:
        for line in fh:
            if '"chemtox"' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            x = r.get("extra") or {}
            pg = x.get("parity_gate") or {}
            if isinstance(pg, dict) and pg.get("assert_parity_checked") == []:
                vacuous[str(x.get("track"))] = vacuous.get(str(x.get("track")), 0) + 1
            if "block_mde_icc1_realised" in x:
                t = str(x.get("track"))
                mde[t] = mde.get(t, 0) + 1
                mde_values.setdefault(t, set()).add(x["block_mde_icc1_realised"])
    return {"vacuous_gate_rows_by_track": vacuous,
            "vacuous_gate_rows_total": sum(vacuous.values()),
            "mde_rows_by_track": mde, "mde_rows_total": sum(mde.values()),
            "mde_values_found": {k: sorted(v) for k, v in mde_values.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="scan and print, write nothing")
    args = ap.parse_args()
    scan = _scan()
    print(json.dumps(scan, indent=1, default=str))
    if args.dry_run:
        return 0
    have: set[str] = set()
    with Path(paths.REGISTRY_PATH).open() as fh:
        for line in fh:
            if "f4_parity_vacuous_disclosure" in line or "mde_key_misnamed_disclosure" in line:
                try:
                    have.add(json.loads(line).get("metric"))
                except ValueError:
                    pass
    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_disclosures",
                     config={"rulings": ["f4_determination_20261216_clause_14",
                                         "reissue03_erratum02_section_4"]},
                     plan_ref=DETERMINATION) as run:
        if "f4_parity_vacuous_disclosure" not in have:
            row = registry.log_result(
                workstream="chemtox", experiment="chemtox_round3_disclosures",
                model="parity_gate", metric="f4_parity_vacuous_disclosure",
                value=float(scan["vacuous_gate_rows_total"]), split="prereg",
                n=scan["vacuous_gate_rows_total"], notes=F4_NOTE,
                extra={"determination": DETERMINATION, "stamp_row": "aa9f4ebced91",
                       "annotates_not_rewrites": True, "rows_affected": scan,
                       "pre_review": True})
            run.note(f"F4 vacuity annotation {row['id']}")
            print("wrote", row["id"])
        else:
            print("F4 annotation already present")
        if "mde_key_misnamed_disclosure" not in have:
            row = registry.log_result(
                workstream="chemtox", experiment="chemtox_round3_disclosures",
                model="block_mde", metric="mde_key_misnamed_disclosure",
                value=float(scan["mde_rows_total"]), split="prereg",
                n=scan["mde_rows_total"], notes=MDE_NOTE,
                extra={"erratum": ERRATUM, "erratum_row": "0f1da0221289",
                       "withdrawn_equal_k": {"T7x": 0.0479, "T8x": 0.0489},
                       "realised": {"T7x": 0.0480, "T8x": 0.0491},
                       "annotates_not_rewrites": True, "rows_affected": scan,
                       "pre_review": True})
            run.note(f"MDE key annotation {row['id']}")
            print("wrote", row["id"])
        else:
            print("MDE annotation already present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
