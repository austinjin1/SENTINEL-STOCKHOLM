# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""WQP discrete loader, version 2 (lead ruling round 3 part 2, E9, 2026-12-07; review W6; re-review
``docs/preregistration/reviews/orbit_v1_rereview_20261207.md`` §5, W-1 to W-6).

The pinned v1 loader ``sentinel.data.matchups.load_wqp`` is **not changed**. Pinned tracks keep it until they are
sealed, because their data pins and side tables were built with it. New tracks opt in to this version by name:
``from sentinel.data.wqp_v2 import load_wqp_v2``.

v2 differs from v1 in exactly two ways.

1. **Only harmonised, QC-passed tables are read.**
   - It reads the ``variable=<v>/data.parquet`` partitions and the station table ``_stations.parquet``.
   - It never reads any other file whose name starts with ``_``. Above all that means ``_qc_rejects.parquet`` (rows
     the WQP build's QC removed) and ``_unmapped.parquet`` (rows that could not be mapped to a harmonised variable).
   - v1 recognises result tables by their columns, so it reads both sidecars as ordinary results.
2. **Same-day duplicate stations are merged, at the sample level** (re-review W-2).
   - A *sample* is every result of one station on one local date for one (variable, characteristic, unit).
   - Its *signature* is the sorted list of its results' (value, censoring flag, detection limit), with values to 12
     significant digits.
   - Two samples are one measurement reported twice when all of these hold:
     - they are at **different** stations within ``radius_m`` (100 m, chord distance) of each other;
     - they share the date, variable, characteristic, unit and signature.
   - Such samples are linked transitively. In each group, the sample of the smallest ``site_id`` is kept and every
     result of the other samples is dropped. A sample is kept or dropped whole, so a station's daily median label can
     never change.
   - The rule depends on the rows' values only, never on their order (tested by shuffling).
   - Rows without coordinates are never merged. Same-station replicates are not touched here; label rules take their
     median downstream.
   - Missing columns raise an error when de-duplication is asked for (W-4).

**Selection** (W-1). A target's results are spread over several partitions: chl-a over ``chla``, ``chla_corrected``
and ``chla_uncorrected``; turbidity over ``turbidity_ntu``, ``turbidity_fnu`` and ``turbidity_ntru``. Two modes exist.
- ``targets=`` mirrors v1. It selects the characteristic names of ``matchups.WQP_TARGETS`` across every harmonised
  partition, so it returns v1's rows minus the sidecars (parity is tested).
- ``variables=`` selects partitions by name. It refuses a selection that covers a target's characteristic names only
  partly, instead of silently dropping, for example, 55 % of the chl-a results. Pass ``allow_partial=True`` to take
  such a selection on purpose.

**Columns** (W-5). :data:`DEFAULT_COLUMNS` is read unless ``columns`` says otherwise; ``columns="all"`` reads every
column.

Every call returns a report: the files read, the sidecars excluded and the rows dropped as duplicates, by variable.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd

from ..core import paths

STATIONS_FILE = "_stations.parquet"
DUP_RADIUS_M = 100.0
EARTH_RADIUS_M = 6_371_008.8
SAMPLE_KEY = ("site_id", "date", "variable", "characteristic", "unit")
DEDUPE_COLS = ("site_id", "lat", "lon", "value", "date", "variable", "characteristic", "unit")
DEFAULT_COLUMNS = ("site_id", "lat", "lon", "activity_start_date", "activity_start_time", "time_utc", "characteristic",
                   "unit", "value", "censored", "detection_limit", "result_id", "depth_m", "activity_relative_depth",
                   "status_class", "sample_fraction", "method_id", "state", "organization", "provider")
RULE = ("load_wqp_v2: harmonised variable=*/data.parquet tables and _stations.parquet only (every other '_' file, incl. "
        "_qc_rejects.parquet and _unmapped.parquet, is never read); same-day duplicate stations merged at the sample "
        "level: two samples (one station, one local date, one variable/characteristic/unit) at different stations "
        "within 100 m with identical sorted (value, censored, detection limit) lists are one measurement; per "
        "transitive group the sample of the smallest site_id is kept whole and the others are dropped whole")


class WqpLoad(NamedTuple):
    results: pd.DataFrame
    stations: pd.DataFrame | None
    files: list[Path]
    report: dict


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else paths.PROCESSED / "wqp_discrete"


def available_variables(root: str | Path | None = None) -> list[str]:
    r = _root(root)
    return sorted(p.name.split("=", 1)[1] for p in r.glob("variable=*") if (p / "data.parquet").is_file())


def _target_names() -> dict[str, tuple[str, ...]]:
    from .matchups import WQP_TARGETS

    return dict(WQP_TARGETS)


def partition_characteristics(root: str | Path | None = None) -> dict[str, set[str]]:
    """Characteristic names present in each harmonised partition (one column read per partition)."""
    import pyarrow.parquet as pq

    r = _root(root)
    out = {}
    for v in available_variables(r):
        col = pq.read_table(r / f"variable={v}" / "data.parquet", columns=["characteristic"]).column(0)
        out[v] = {str(x) for x in col.unique().to_pylist() if x is not None}
    return out


def target_partitions(targets: Sequence[str], root: str | Path | None = None) -> dict[str, list[str]]:
    """{target: partitions holding any of its WQP_TARGETS characteristic names}."""
    names = _target_names()
    unknown = sorted(set(targets) - set(names))
    if unknown:
        raise KeyError(f"unknown target(s) {unknown}; targets are {sorted(names)}")
    pc = partition_characteristics(root)
    return {t: sorted(v for v, ch in pc.items() if ch & set(names[t])) for t in targets}


def check_variable_selection(variables: Sequence[str], root: str | Path | None = None) -> dict:
    """W-1 guard: for every target whose characteristic names occur in a selected partition, every partition
    holding that target's names must be selected. Returns {target: missing partitions} (empty = complete)."""
    names = _target_names()
    pc = partition_characteristics(root)
    sel = set(variables)
    missing = {}
    for t, nm in names.items():
        holders = {v for v, ch in pc.items() if ch & set(nm)}
        if holders & sel and holders - sel:
            missing[t] = sorted(holders - sel)
    return missing


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * EARTH_RADIUS_M


def _canon(x: float) -> str:
    return "nan" if not np.isfinite(x) else f"{float(x):.12g}"


def dedupe_same_day_stations(res: pd.DataFrame, radius_m: float = DUP_RADIUS_M) -> tuple[pd.DataFrame, dict]:
    """Drop cross-station same-day duplicate samples (see the module docstring). Returns (kept rows, report)."""
    rep = {"rule": "sample level (re-review W-2)", "n_in": int(len(res)), "n_dropped": 0, "n_samples_dropped": 0,
           "n_groups": 0, "dropped_by_variable": {}, "radius_m": radius_m}
    missing = sorted(set(DEDUPE_COLS) - set(res.columns))
    if missing:
        raise ValueError(f"dedupe_same_day_stations: required columns {missing} are missing (re-review W-4)")
    if res.empty:
        return res, rep
    res = res.reset_index(drop=True)
    ok = res["lat"].notna().to_numpy() & res["lon"].notna().to_numpy()
    sites = res.loc[ok, ["site_id", "lat", "lon"]].drop_duplicates("site_id").reset_index(drop=True)
    if len(sites) < 2:
        return res, rep
    from scipy.spatial import cKDTree

    pairs = cKDTree(_xyz(sites.lat.to_numpy(float), sites.lon.to_numpy(float))).query_pairs(
        r=radius_m, output_type="ndarray")
    if not len(pairs):
        return res, rep
    s = sites.site_id.astype(str).to_numpy()
    a, b = s[pairs[:, 0]], s[pairs[:, 1]]
    sp = pd.DataFrame({"site_a": np.where(a < b, a, b), "site_b": np.where(a < b, b, a)}).drop_duplicates()
    sp = sp[sp.site_a != sp.site_b]
    near = set(sp.site_a) | set(sp.site_b)
    cens = res["censored"].fillna(False).astype(bool) if "censored" in res else pd.Series(False, index=res.index)
    dl = pd.to_numeric(res["detection_limit"], errors="coerce") if "detection_limit" in res else \
        pd.Series(np.nan, index=res.index)
    val = pd.to_numeric(res["value"], errors="coerce")
    item = pd.Series([f"{_canon(v)}|{int(c)}|{_canon(d)}" for v, c, d in zip(val, cens, dl)], index=res.index)
    rr = pd.DataFrame({"_row": np.arange(len(res)), **{k: res[k].astype(str) for k in SAMPLE_KEY}, "item": item})
    rr = rr[ok & rr.site_id.isin(near).to_numpy()]
    if rr.empty:
        return res, rep
    smp = rr.groupby(list(SAMPLE_KEY), sort=True).agg(sig=("item", lambda x: ";".join(sorted(x))),
                                                      rows=("_row", list)).reset_index()
    smp["sid"] = np.arange(len(smp))
    k = [c for c in SAMPLE_KEY if c != "site_id"] + ["sig"]
    A = sp.merge(smp[["site_id", *k, "sid"]].rename(columns={"site_id": "site_a"}), on="site_a")
    AB = A.merge(smp[["site_id", *k, "sid"]].rename(columns={"site_id": "site_b"}), on=["site_b", *k],
                 suffixes=("_a", "_b"))
    if AB.empty:
        return res, rep
    ia, ib = AB.sid_a.to_numpy(), AB.sid_b.to_numpy()
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nodes = np.unique(np.concatenate([ia, ib]))
    pos = {n: i for i, n in enumerate(nodes)}
    g = coo_matrix((np.ones(len(ia)), ([pos[x] for x in ia], [pos[x] for x in ib])), shape=(len(nodes), len(nodes)))
    ncomp, lab = connected_components(g, directed=False)
    comp = smp.set_index("sid").loc[nodes, ["site_id", "rows"]].assign(comp=lab)
    keep = comp.sort_values(["comp", "site_id"]).groupby("comp").head(1).index
    drop_s = comp.loc[~comp.index.isin(keep)]
    drop = np.array(sorted(r for rows in drop_s.rows for r in rows), dtype=np.int64)
    rep.update(n_groups=int(ncomp), n_dropped=int(len(drop)), n_samples_dropped=int(len(drop_s)),
               dropped_by_variable={str(v): int(n) for v, n in res.loc[drop, "variable"].value_counts().items()})
    return res.drop(index=drop).reset_index(drop=True), rep


def load_wqp_v2(targets: Sequence[str] | None = None, *, variables: Sequence[str] | None = None,
                root: str | Path | None = None, columns: Sequence[str] | str | None = None, dedupe: bool = True,
                radius_m: float = DUP_RADIUS_M, allow_partial: bool = False) -> WqpLoad:
    """Harmonised WQP results plus stations.

    Give ``targets`` (v1's characteristic selection; recommended) or ``variables`` (partitions by name). With
    neither, every partition is read. ``columns``: default :data:`DEFAULT_COLUMNS`; ``"all"`` for every column.
    ``variable`` comes from the partition name, ``target`` (targets mode) from the characteristic, and ``date`` is
    the local sampling date (``activity_start_date``)."""
    import pyarrow.parquet as pq

    if targets is not None and variables is not None:
        raise ValueError("give targets= or variables=, not both")
    r = _root(root)
    avail = available_variables(r)
    names = _target_names()
    filt_names = None
    if targets is not None:
        tp = target_partitions(targets, r)
        want = sorted({v for vs in tp.values() for v in vs})
        filt_names = sorted({n for t in targets for n in names[t]})
        mode = {"mode": "targets", "targets": list(targets), "partitions_by_target": tp}
    else:
        want = list(variables) if variables is not None else avail
        unknown = sorted(set(want) - set(avail))
        if unknown:
            raise FileNotFoundError(f"no harmonised table for variable(s) {unknown} under {r}")
        missing = check_variable_selection(want, r) if variables is not None else {}
        if missing and not allow_partial:
            raise ValueError(f"partial target selection {missing}: these partitions also hold the selected targets' "
                             "characteristic names (re-review W-1). Use targets=, add the partitions, or pass "
                             "allow_partial=True on purpose")
        mode = {"mode": "variables", "variables": want, "partial_targets": missing}
    base = set(DEDUPE_COLS) - {"date", "variable"} | {"activity_start_date", "censored", "detection_limit",
                                                      "result_id"}
    res, used = [], []
    for v in want:
        f = r / f"variable={v}" / "data.parquet"
        cols = set(pq.ParquetFile(f).schema_arrow.names)
        if columns == "all":
            keep = sorted(cols)
        else:
            keep = sorted(c for c in cols if c in set(columns or DEFAULT_COLUMNS) | base)
        filters = [("characteristic", "in", filt_names)] if filt_names is not None else None
        df = pq.read_table(f, columns=keep, filters=filters).to_pandas()
        df.insert(0, "variable", v)
        res.append(df)
        used.append(f)
    out = pd.concat(res, ignore_index=True) if res else pd.DataFrame()
    if "activity_start_date" in out:
        out["date"] = pd.to_datetime(out["activity_start_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if targets is not None and "characteristic" in out:
        n2t = {n: t for t in targets for n in names[t]}
        out["target"] = out["characteristic"].map(n2t)
    stations = None
    sf = r / STATIONS_FILE
    if sf.is_file():
        stations = pd.read_parquet(sf)
        used.append(sf)
    excluded = sorted(p.name for p in r.glob("_*.parquet") if p.name != STATIONS_FILE)
    report = {"rule": RULE, "root": str(r), **mode, "files_read": [str(p) for p in used],
              "sidecars_excluded": excluded, "n_rows_read": int(len(out))}
    if dedupe:
        out, rep = dedupe_same_day_stations(out, radius_m)
        report["dedupe"] = rep
    report["n_rows_out"] = int(len(out))
    return WqpLoad(out, stations, used, report)
