#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Report, label-free, each England sample's 150-bp view loss (lead ruling EA-3; England driver review E10).

**What is lost, declared against M3E §2.3.** M3E §2.3 says "two views stored". In fact the read stream stores only
the 230-bp windows, and the 150-bp view truncates the windows that survived filtering. A read in a 230-bp singleton
window, dropped by the ≥ 2-reads rule, is therefore also lost from the 150-bp view.

**The measure.** Per run, the loss is (pass − retained) / pass:
- *pass* counts reads whose 230-bp window passed EE ≤ 1 with no N;
- *retained* counts reads in windows with at least 2 reads.

Both come from the stream's per-run stats (`processed/ea_biofilm/run_stats.parquet`, kept across passes since the
E10 change).

**Scope.** The frozen runs of the ids file, or before it the runs with at least 1,000 retained reads.

**Record.** One row: experiment `microbe_round3/ea_stream_qc`, split `m3e_qc/label_free`, metric `ea_150bp_loss_median`,
with the quartiles and the 5 % flag. The EA guard does not recognise the row; it is label-free. **If the median
exceeds 5 %, bring it to the lead before the EA freeze.**

    PYTHONPATH=. python -B scripts/data/microbe_ea_150_loss.py [--log]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

LIMIT = 0.05


def losses(stats: pd.DataFrame) -> pd.Series:
    p = stats["pass"].astype(float)
    return ((p - stats["retained_reads"].astype(float)) / p.where(p > 0)).rename("loss_150bp_view")


def main(argv=None) -> int:
    from sentinel.core import paths
    from sentinel.models.microbe import testlook_ea as EA

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args(argv)
    st = pd.read_parquet(paths.PROCESSED / "ea_biofilm" / "run_stats.parquet").drop_duplicates("run", keep="last")
    st = st.set_index(st["run"].astype(str))
    try:
        runs = sorted(map(str, EA.load_ids()["runs"]))
        scope = "frozen runs (ids file)"
    except EA.ProtectedDataError:
        runs = sorted(st.index[st["retained_reads"] >= 1000])
        scope = "runs with >= 1,000 retained reads (before the ids freeze)"
    loss = losses(st.reindex(runs))
    q = loss.quantile([0.25, 0.5, 0.75])
    rec = {"scope": scope, "n_runs": int(loss.notna().sum()), "n_missing_stats": int(loss.isna().sum()),
           "quartiles": [float(x) for x in q], "median": float(q.loc[0.5]), "flag_over_5pct": bool(q.loc[0.5] > LIMIT)}
    print(json.dumps(rec, indent=1))
    if a.log and np.isfinite(rec["median"]):
        from sentinel.core.registry import log_result

        row = log_result(workstream="M3-microbe", experiment="microbe_round3/ea_stream_qc", model="ea_stream",
                         metric="ea_150bp_loss_median", value=rec["median"], split="m3e_qc/label_free",
                         n=rec["n_runs"], extra=rec, notes="ruling EA-3: label-free 150-bp view loss per sample")
        print("row", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
