# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free checks of the TF25 look, run before the FREEZE and before the claim (review F3).

Every condition that would stop `score` after the seal is found here, while TF25 is unspent. The checks use key and
metadata columns, and value presence only (entry 23 §23.0 places label presence before the look).

**`presence_results(site_ids)`.** It returns the rows that
`load_wqp_v2(targets=LOADER_TARGETS, columns=LOADER_COLUMNS)` reads at the given sites:
- same partitions, same columns, same characteristic filter, plus a `site_id` filter;
- `value` and `detection_limit` are reduced to presence (1.0 where present, NaN otherwise) inside Arrow, so no
  label-side number leaves Arrow (re-review R5).

`load_wqp_v2`'s same-day duplicate merge compares values, so it is not applied here. The frame is a superset of the
rows the look will see. The per-row guards and the sample-key guard that pass on a superset also pass after the
merge. The depth guard is reported with its margin (the number of kept non-Secchi samples with a depth).

**`label_free_checks(chips, pairs, presence)`.** It runs the look's own `tf25_labels.tf25_labels` on the presence
frame, so every guard fires on the same code:
- partition routing;
- censored-with-value;
- sample-key uniqueness;
- the orbit depth guard;
- the internal invariants.

Only step counts are kept. The dummy label values are discarded unread.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...data import wqp_v2 as V2
from . import tf25_labels as LB


PRESENCE_ONLY = ("value", "detection_limit")       # label-side numbers: reduced to presence inside Arrow


def presence_results(site_ids, root=None) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    r = V2._root(root)
    sites = sorted({str(s) for s in site_ids})
    targets = list(LB.LOADER_TARGETS)
    names = V2._target_names()
    tp = V2.target_partitions(targets, r)
    want = sorted({v for vs in tp.values() for v in vs})
    filt = sorted({n for t in targets for n in names[t]})
    base = set(V2.DEDUPE_COLS) - {"date", "variable"} | {"activity_start_date", "censored", "detection_limit",
                                                          "result_id"}
    out = []
    for v in want:
        f = r / f"variable={v}" / "data.parquet"
        cols = set(pq.ParquetFile(f).schema_arrow.names)
        keep = sorted(c for c in cols if c in set(LB.LOADER_COLUMNS) | base)
        tab = pq.read_table(f, columns=keep, filters=[("characteristic", "in", filt), ("site_id", "in", sites)])
        for col in PRESENCE_ONLY:                      # value AND detection limit: presence only (re-review R5)
            if col in tab.column_names:
                present = pc.is_valid(tab[col])
                dummy = pc.if_else(present, pa.scalar(1.0), pa.scalar(None, pa.float64()))
                tab = tab.set_column(tab.column_names.index(col), col, dummy)
        df = tab.to_pandas()
        df.insert(0, "variable", v)
        out.append(df)
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if "activity_start_date" in res:
        res["date"] = pd.to_datetime(res["activity_start_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if "characteristic" in res:
        n2t = {n: t for t in targets for n in names[t]}
        res["target"] = res["characteristic"].map(n2t)
    return res


def label_free_checks(chips: pd.DataFrame, pairs: pd.DataFrame, presence: pd.DataFrame) -> dict:
    """The look's label function on the presence frame. A guard that fires raises ``TF25LabelError`` here, before
    the FREEZE. Returns label-free counts: rows and samples per step, and presence-based label counts per target."""
    msgs: list[str] = []
    out, rep = LB.tf25_labels(chips, pairs, presence, log=msgs.append)
    n = {t: int((out[f"n_{t}"] > 0).sum()) for t in LB.LABELS}
    return {"log": msgs, "report": rep, "chips_with_a_present_label": n, "n_chips": int(len(out)),
            "dt_label_days_present": int(np.isfinite(out["dt_label_days"].to_numpy(float)).sum())}


__all__ = ["PRESENCE_ONLY", "presence_results", "label_free_checks"]
