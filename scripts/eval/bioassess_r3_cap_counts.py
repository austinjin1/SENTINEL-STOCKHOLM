#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Counts only: labelled training rows per target in the M5-X design, against the 60,000-row comparator cap.

Purpose: register the counts behind the 2026-12-07 correction that the RF / LightGBM / MEMLM row cap (60,000;
`xdev.RF_MAX_ROWS`) never bound in M5-X. TabPFN's cap (6,000) did.

For each block, target and label variant ("same"; "multi" where the target is shared), the script counts the
labelled rows in the whole design. Same-continent rows are those of `xdev.labels`. The whole design is an upper bound
for every training pool of both the development and the test designs. The script also counts the UK rows with any
union target, i.e. the rows BioSet's multi-target loss uses.

Availability masks only (`notna`): no label value is summarised. Rows go to registry experiment
`bioassess_round3/cap_counts`, written from this file inside `TrainingRun`.

    python -B scripts/eval/bioassess_r3_cap_counts.py --log
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import xdev as XD

NOTE = ("Counts only (availability masks): labelled rows per target in the whole M5-X design, an upper bound for every "
        "M5-X training pool, against the 60,000-row RF/LightGBM/MEMLM cap (xdev.RF_MAX_ROWS) and the 6,000-row TabPFN "
        "cap. Backs the 2026-12-07 correction that the 60k cap never bound. Round-3, M5.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    cfg = {"script_sha256": file_sha256(Path(__file__)), "rf_cap": XD.RF_MAX_ROWS, "tabpfn_cap": XD.TABPFN_MAX_ROWS}
    with TrainingRun("bioassess", "bioassess_round3/cap_counts", config=cfg,
                     data=["nars_streams", "nars_lakes", "uk_ea_ecology"],
                     plan_ref="docs/plans/round3/M5_round3_plan.md §3.6 (correction)") as run:
        S, frozen, D = XD.load_context()
        ids = pd.Index(D.samples.index)
        out = []
        for b in XD.BLOCKS:
            for t in XD.TARGETS[b]:
                for v in XD.variants_for(t):
                    n = int(np.isfinite(XD.labels(D, b, t, ids, v)).sum())
                    out.append((b, t, v, n))
                    print(f"{b} {t:26s} {v:5s} labelled rows in design: {n:6d}  binds 60k cap: {n > XD.RF_MAX_ROWS}",
                          flush=True)
        uk = (D.samples["source"] == "uk").to_numpy()
        anyl = np.zeros(len(uk), bool)
        for c in XD.UNION_COLUMNS:
            if c in D.Y:
                anyl |= np.isfinite(D.Y[c].to_numpy(float))
        n_union = int((anyl & uk).sum())
        print(f"UK rows with any union target labelled: {n_union}", flush=True)
        run.metric("max_labelled_rows", max(n for *_, n in out))
        if a.log:
            for b, t, v, n in out:
                log_result(workstream="bioassess", experiment="bioassess_round3/cap_counts", model="none (counts)",
                           metric="n_labelled_rows_in_design", value=float(n), split=f"M5-X design, {b}, {v}",
                           target=t, n=n, notes=NOTE,
                           extra={"binds_rf_cap": n > XD.RF_MAX_ROWS, "binds_tabpfn_cap": n > XD.TABPFN_MAX_ROWS,
                                  "variant": v})
            log_result(workstream="bioassess", experiment="bioassess_round3/cap_counts", model="none (counts)",
                       metric="n_uk_rows_any_union_target", value=float(n_union), split="M5-X design, UK", n=n_union,
                       notes=NOTE, extra={"union_columns": list(XD.UNION_COLUMNS)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
