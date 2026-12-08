# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The dev02 §4.5 decisions from the I-08 counts alone (England driver review fix E7). Used by the count-only script
to write them, and by the look driver to recompute them before the claim instead of trusting the freeze."""

from __future__ import annotations

import json
import os
from pathlib import Path

MIN_LINK = 0.90
MIN_N = 500
MIN_GROUPS, MIN_PER_GROUP = 10, 10
NAME = "microbe_ea_counts.json"


def count_cells(linked, cols: dict, group_of) -> tuple[dict, dict]:
    """England re-check X-1. Per head and letter group, over the linked runs (the index of ``linked``):
    - the labelled cells, i.e. those the scorer itself counts: ``isfinite(labels.transform(cell, head))``
      (``labels.labelled`` with the head; X-1, N-2);
    - the non-empty cells that do not parse ("NA", "<0.01", other text).
    Counts only."""
    import pandas as pd

    from sentinel.models.microbe_ea import labels as LB

    gkey = pd.Series(group_of).reindex(linked.index).to_numpy()
    lab, nonnum = {}, {}
    for h, col in cols.items():
        nonempty = (linked[col].notna() & (linked[col].astype(str).str.strip() != "")).to_numpy()
        ok = LB.labelled(linked[col].to_numpy(), h).to_numpy() & nonempty      # N-2: the scorer's own test
        lab[h] = {g: int(n) for g, n in pd.Series(ok).groupby(gkey).sum().items()}
        nonnum[h] = {g: int(n) for g, n in pd.Series(nonempty & ~ok).groupby(gkey).sum().items()}
    return lab, nonnum


def decisions(counts: dict, n_grouped: int, added) -> dict:
    link = counts["n_linked"] / n_grouped if n_grouped else 0.0
    demoted = []
    for h in added:
        per = counts["labelled_by_head_group"].get(h, {})          # X-1: cells that parse to a finite number
        n = sum(per.values())
        big = sum(1 for v in per.values() if v >= MIN_PER_GROUP)
        if n < MIN_N or big < MIN_GROUPS:
            demoted.append(h)
    return {"link_fraction": link, "added_family": "run" if link >= MIN_LINK else "not_run",
            "demoted_by_counts": sorted(demoted)}


def check_against(fr: dict, ids: dict, counts_file: Path) -> dict:
    """Recompute the decisions from the pinned count file. The file must be read-only, and pinned in the freeze's
    artifacts. The decisions must equal the freeze's ``design.added_family`` and ``design.demoted_by_counts``."""
    from sentinel.models.microbe import testlook_ea as EA
    from sentinel.models.microbe_ea import plan as PL

    f = Path(counts_file)
    if not f.is_file() or os.stat(f).st_mode & 0o777 != 0o444:
        raise EA.ProtectedDataError(f"{f} is missing or not read-only (E7)")
    pins = {Path(k).name: v for k, v in (fr.get("artifacts") or {}).items()}
    if pins.get(f.name) != EA.sha_file(f):
        raise EA.ProtectedDataError(f"{f.name} is not pinned in the freeze's artifacts (E7)")
    rec = json.loads(f.read_text())
    dec = decisions(rec["counts"], len(ids["runs"]), PL.ADDED)
    des = fr["design"]
    if dec["added_family"] != des.get("added_family", "run") or dec["demoted_by_counts"] != sorted(
            des.get("demoted_by_counts", [])):
        raise EA.ProtectedDataError(f"the freeze's §4.5 decisions differ from those recomputed from the counts: {dec}")
    return dec
