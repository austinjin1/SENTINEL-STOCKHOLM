#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The I-08 count-only script for the England labels (deviations 02 §5.4 and §4.5; deviations 03 §2.1; England driver
review fixes E7 and E16).

**Run once, with ``python -I``, only after the lead's written approval** (as L4 for the header check).

**What it emits: counts only.** No value, range, mean, quantile or censoring share.
- The number of frozen runs whose ENA `sample_title` links to a label-file id, exactly.
- For each mapped determinand (dev02 §4.2, TON and the nitrate-N sensitivity), per letter group over the linked
  runs:
  - the number of **labelled** cells, i.e. cells that parse to a finite number exactly as the scorer parses them
    (`labels.labelled`; England re-check X-1);
  - beside it, the number of non-empty cells that do not parse ("NA", "<0.01", other text). This is a count only.
- The §4.5 decisions, taken from those counts:
  - the added family runs only if at least 90 % of the grouped runs link;
  - an added head is demoted when it has fewer than 500 linked labelled samples, or fewer than 10 letter groups
    with at least 10 each.
- **The units of every mapped column (E16),** from the Zenodo record's description. These are metadata, not values.

**Outputs.**
- `docs/preregistration/microbe_ea_counts.json`, written once with O_EXCL, set to 0444. The EA freeze pins it, and
  the driver recomputes the decisions from it.
- One pre-look row `counts_only`: experiment `microbe_ea_test`, split `ea_england/counts_only`.

    python -I -B scripts/data/microbe_ea_counts_only.py --approval <lead approval reference>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = REPO / "docs" / "preregistration" / "microbe_ea_counts.json"
# E16: units from the Zenodo record 18668846 description (3-month means before sampling); metadata, not values
UNITS = {"TN_oxidised": "mg/L (total oxidised nitrogen)", "Nitrate_N": "mg/L as N", "TP": "mg/L",
         "DOC": "mg/L", "Conductivity": "at 25 °C; unit not stated (EA reports µS/cm)", "DO": "mg/L",
         "pH": "pH units", "Chloride": "mg/L", "DO_sat": "% saturation", "Ammoniacal_N": "mg/L as N"}


def main(argv=None) -> int:
    import pandas as pd

    from sentinel.core import paths
    from sentinel.models.microbe import testlook_ea as EA
    from sentinel.models.microbe_ea import labels as LB
    from sentinel.models.microbe_ea import plan as PL

    ap = argparse.ArgumentParser()
    ap.add_argument("--approval", required=True, help="reference to the lead's written approval of this run")
    a = ap.parse_args(argv)
    if not sys.flags.isolated:
        raise SystemExit("run with python -I")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the count-only script runs once")
    ids = EA.load_ids()
    pinned = [r for r in EA.test_rows() if r.get("metric") == "label_pinned"]
    if len(pinned) != 1:
        raise SystemExit("exactly one label_pinned row is required")
    lab = Path(pinned[0]["extra"]["path"])
    if hashlib.sha256(lab.read_bytes()).hexdigest() != pinned[0]["extra"]["sha256"]:
        raise SystemExit("the label file differs from its label_pinned row")
    table, read_rep = LB.read_labels(lab)
    runs = sorted(map(str, ids["runs"]))
    group = {str(r): g for g, rs in ids["runs_by_group"].items() for r in rs}
    samples = pd.read_parquet(paths.PROCESSED / "ea_biofilm" / "samples.parquet")
    linked, link_rep = LB.link(table, samples, runs, "sample_title")
    cols = {**PL.COLUMN_MAP, **PL.SENSITIVITY}
    from sentinel.models.microbe_ea.counts import count_cells

    per, nonnum = count_cells(linked, cols, group)                 # X-1: labelled = parses to a finite number
    counts = {"n_linked": link_rep["n_linked"], "n_runs": link_rep["n_runs"], "labelled_by_head_group": per,
              "non_numeric_by_head_group": nonnum,
              "n_ids_duplicated_in_label_file": read_rep["n_ids_duplicated"], "n_label_rows": read_rep["n_rows"]}
    from sentinel.models.microbe_ea.counts import decisions

    dec = decisions(counts, len(runs), PL.ADDED)
    rec = {"approval": a.approval, "label_sha256": pinned[0]["extra"]["sha256"], "ids_sha256": EA.sha_file(EA.ids_file()),
           "counts": counts, "decisions": dec, "units": {h: UNITS[c] for h, c in cols.items()},
           "rule": "dev02 §4.5: link >= 0.90 of grouped runs; head demoted if < 500 linked labelled or < 10 groups with >= 10"}
    fd = os.open(OUT, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1))
    os.chmod(OUT, 0o444)
    from sentinel.core.registry import log_result

    row = log_result(workstream="M3-microbe", experiment="microbe_ea_test", model="microbe_ea_counts_only",
                     metric="counts_only", value=float(counts["n_linked"]), split="ea_england/counts_only",
                     extra={"counts_sha256": EA.sha_file(OUT), "n_runs": counts["n_runs"],
                            "labelled_by_head_group": counts["labelled_by_head_group"],
                            "non_numeric_by_head_group": counts["non_numeric_by_head_group"]},
                     notes="I-08 count-only output (counts and decisions only; no label value)")
    print(json.dumps({"out": str(OUT), "row": row["id"], "decisions": dec}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
