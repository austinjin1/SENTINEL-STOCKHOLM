# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England labels, for the look's scorer only (M3E §2.4–§2.5; deviations 02 §4.2 and §5.4).

**This module opens no file by itself.** :func:`read_labels` reads the path that ``testlook_ea.label_file`` returned
inside the scoring window.

**Rules.**
- **Join by id only, never by row order.** The label file's first column (its header is empty) holds the sample id.
  It is matched exactly, after stripping white space, to the ENA field fixed in the EA freeze (``sample_title``
  unless the freeze says otherwise).
- An id that occurs more than once in the label file, or a key that more than one frozen run shares, cannot be
  linked unambiguously. It is left out and counted.
- Values are parsed as numbers. Anything else (empty, ``NA``) is missing. Censored values are used as the authors
  provide them (M3E §2.4).
- Each head keeps its NEON transform and floor (dev02 §4.2), e.g. ``log_no3`` = log10(max(TON, 0.001)).
  ``log_no3:nitrate`` (the sensitivity) uses the ``log_no3`` transform.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def spec(head: str) -> tuple:
    from sentinel.data.microbe_geo import GEO
    from sentinel.models.microbe.design import TARGETS

    h = head.split(":")[0]
    if h in TARGETS:
        return TARGETS[h]
    if h in GEO:
        return GEO[h]
    raise KeyError(f"no NEON transform for head {head!r}")


def transform(values, head: str) -> pd.Series:
    _, how, floor = spec(head)
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    if how == "log10":
        return np.log10(np.maximum(v, floor))
    if how == "identity":
        return v
    raise ValueError(f"unknown transform {how!r}")


def labelled(values, head: str | None = None) -> pd.Series:
    """England re-check X-1: a cell is labelled only if it parses to a finite number, exactly as :func:`transform`
    parses it. "NA", "<0.01" and other text are unlabelled. With ``head`` it is exactly the scorer's own test,
    ``isfinite(transform(values, head))`` (re-check N-2: a literal "-inf" on a log10 head is floored, so labelled)."""
    if head is not None:
        v = transform(values, head)
        return pd.Series(np.isfinite(v.to_numpy(float)), index=v.index)
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    return pd.Series(np.isfinite(v.to_numpy()), index=v.index)


def read_labels(path) -> tuple[pd.DataFrame, dict]:
    """(table indexed by label id, report). Every cell stays text here; :func:`transform` parses it."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    idc = raw.columns[0]
    ids = raw[idc].astype(str).str.strip()
    dup = ids.duplicated(keep=False).to_numpy()
    rep = {"n_rows": int(len(raw)), "id_column": str(idc), "n_ids_duplicated": int(dup.sum()),
           "columns": [str(c) for c in raw.columns[1:]]}
    tab = raw.loc[~dup].drop(columns=[idc])
    tab.index = pd.Index(ids[~dup].to_numpy(), name="label_id")
    return tab, rep


def link(table: pd.DataFrame, samples: pd.DataFrame, runs, ea_field: str) -> tuple[pd.DataFrame, dict]:
    """The label rows re-indexed by ENA run through ``samples[ea_field]`` (exact match). ``samples`` holds a
    ``sample_id`` column (the run). Unlinked runs get missing values."""
    runs = pd.Index(list(map(str, runs)), name="sample_id")
    s = samples.assign(sample_id=samples["sample_id"].astype(str)).drop_duplicates("sample_id").set_index("sample_id")
    if ea_field not in s.columns:
        raise KeyError(f"the England samples have no field {ea_field!r}")
    key = s[ea_field].reindex(runs).astype(str).str.strip()
    shared = key.duplicated(keep=False).to_numpy() | s[ea_field].reindex(runs).isna().to_numpy()
    out = table.reindex(key.to_numpy())
    out.index = runs
    out.loc[shared] = np.nan
    linked = key.isin(table.index).to_numpy() & ~shared
    rep = {"n_runs": int(len(runs)), "n_linked": int(linked.sum()), "n_keys_shared_or_missing": int(shared.sum()),
           "link_fraction": float(linked.mean()) if len(runs) else float("nan"), "ea_field": ea_field}
    return out, rep


def heads_table(linked: pd.DataFrame, column_map: dict) -> tuple[pd.DataFrame, dict]:
    """{head: transformed label} for the heads of ``column_map`` (head -> label column), indexed by run, with the
    number of usable labels per head."""
    out, n = {}, {}
    for head, col in column_map.items():
        if col not in linked.columns:
            raise KeyError(f"the label file has no column {col!r} for {head}")
        out[head] = transform(linked[col], head).to_numpy()
        n[head] = int(np.isfinite(out[head]).sum())
    return pd.DataFrame(out, index=linked.index), n
