# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Same-sensor mask for the daily min and max of the SENTINEL-Sonde cube (plan D-1, review W6; codepin07 review F7).

**Authority.** `docs/preregistration/sonde_round3_amendment.md` §5.1 (stamped; it governs): "on a day where
`<var>_min_ts` or `<var>_max_ts` differs from `<var>_mean_ts`, min and max are set missing. ... It is applied to every
model, and counts are registered." Plan row D-1 (`docs/plans/round3/M1_round3_plan.md`): "keeps min and max only where
their `ts` equals the mean's `ts`"; never rewrite the hashed `sonde_daily` tiers.

**Why.** The stamped `sentinel.data.sonde_daily.splice_site` picks the primary series per (parameter, statistic) by
length, so one day's min, mean and max can come from different sensors. Each tier value keeps its series id in
`<var>_<stat>_ts` (non-null exactly where the value is).

**Sensor, not raw id (needs the lead's confirmation).** NWIS gives every daily STATISTIC its own `ts_id`, so a raw
`<f>_min_ts` never equals `<f>_mean_ts`, even on one sensor. Raw-id equality masks 91–100 % of the min/max site-days of
the train/val cube. The same defect hit M6's first pool build (`scripts/data/hydromet_r3_us_pool.py`, W6 comment).
- Like M6, the sensor of a series is its `loc_web_ds` (sublocation) in the DV series catalog
  (`raw/usgs_dv/dv_series_catalog.parquet`; stripped; "" = the site's default location).
- A series id missing from the catalog is its own unverified sensor, so it never matches.
- "`<f>_min_ts` differs from `<f>_mean_ts`" is read as "maps to a different sensor".

**The rule.** It applies per site, per day d, and per family f (e.g. `do_mgl`) that has a daily-tier `f_min` or `f_max`
variable in the cube:
- **Mean present** (`f_mean_ts` non-null on d): if the min's or the max's sensor differs from the mean's, **both**
  `f_min` and `f_max` are set missing (the amendment's wording). Partner statistics count even when they are not cube
  variables, e.g. `spcond_uscm_min_ts` for `spcond_uscm_max`.
- **Mean missing** (no `f_mean_ts` on d, including sites with no mean series at all): the stamped text does not say
  what "differs from" a missing id means. ``mean_missing`` picks the reading, and the counts of all three readings are
  always returned (``by_mean_missing_policy``) for the lead's ruling:
  - ``"pair"`` (default): masked only where both min and max are present and come from different sensors. Then a
    day's statistics come from one sensor, which is M6's W6 rule. On the train/val cube it masks 0.2–0.9 % of
    min/max site-days at 5–36 sites per variable. No site leaves `prepare_data`'s site set;
  - ``"mask"`` (the plan's literal "keeps ... only where ... equals"): every min/max on such a day is masked. That is
    7–9 % of T/DO/SC and 46 % of turbidity-max site-days, mostly single-sensor days whose mean was QC-masked or never
    published. Four sites (three with an hourly table) would have left the site set;
  - ``"keep"``: not tested (the amendment's wording, if a missing id cannot "differ").
- Only `data.cube.y` changes, in place. The provisional flags are untouched (they are never read where the value is
  NaN). The mean and every other variable are untouched. The tier files are never written.

**What is read.** For the cube's own sites only:
- the tier file's parquet schema (footer), then the date index column and the `<f>_{min,mean,max}_ts` columns, for
  rows dated inside the cube. Never a value column;
- the catalog columns `site_no, data_type_cd, parm_cd, stat_cd, ts_id, loc_web_ds`, filtered at read time to the
  cube's sites and the masked families' parameters.

Reserved sites are refused (`sentinel.data.reserved`), test-role sites are refused, and so are dates after the val
block.

**What `prepare_v2` derived from the unmasked min/max before returning, and the remedy.**
1. `add_derived_targets`: `do_amp_mgl` = DO max − DO min, and `temp_c_7dadm` (7-day mean of T max). `do_pctsat`
   reads means only.
   - Remedy (:func:`recompute_after_mask`): the stamped `prep.add_derived_targets` is re-run on a proxy cube of its
     five inputs (site chunks), and the two derived series are copied back.
2. `apply_reference_window_climatology`: the reference-window climatology (`clim_mean`, `clim_std`), the issue rule
   `ref_issue_start` and eligibility (≥ 365 observed days, window inside the loaded dates). This covers every masked
   and derived variable.
   - Remedy: the stamped function is re-run on the masked cube. Untouched variables must come back bitwise identical
     (checked).
3. `common.prepare_data`: which sites stay in the cube (≥ 1 variable with a finite training-years climatology, over
   all `V2_VARS` including min/max).
   - This cannot be recomputed without re-running the stamped loader. :func:`recompute_after_mask` instead counts,
     with the stamped `climatology`, the affected sites that `prepare_data` would have dropped had the mask come
     first. Those sites stay in the cube (and in the folds pool when they have an hourly table): the lead rules.

**Order.** :func:`apply_same_sensor_mask` refuses once a baseline or row has been built. It sets `ref_issue_start` to
None (the stamped "issue rule not built" state), so any row, tensor or `clim_usable` call fails until
:func:`recompute_after_mask` has run. Call both right after `prepare_v2` returns, before any hourly join, product,
tensor or feature.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.data.reserved import assert_no_reserved, exclude_reserved
from sentinel.data.sonde_splits import TIME_BLOCKS
from sentinel.data.sources.usgs_legacy import ALL_PARAMS, STATS
from sentinel.models.sonde.data import SITE_DIR, Cube, climatology

RULE = ("sonde_round3_amendment §5.1 (plan D-1, review W6): on a site-day where the sensor of <f>_min_ts or "
        "<f>_max_ts differs from the sensor of <f>_mean_ts, <f>_min and <f>_max are set missing; sensor = loc_web_ds "
        "of the series in the DV series catalog")
SENSOR_KEY = "loc_web_ds (raw/usgs_dv/dv_series_catalog.parquet)"
CATALOG = paths.RAW / "usgs_dv" / "dv_series_catalog.parquet"
CATALOG_COLUMNS = ["site_no", "data_type_cd", "parm_cd", "stat_cd", "ts_id", "loc_web_ds"]
UNKNOWN = "\x00unknown:"                                # prefix of a series id absent from the catalog (own sensor)
SAME_SENSOR_STATS = ("min", "max")
REF_STAT = "mean"
MEAN_MISSING_POLICIES = ("mask", "pair", "keep")
DEFAULT_MEAN_MISSING = "pair"                           # lead to confirm (module docstring)
TIER_FAMILIES = frozenset(ALL_PARAMS.values())          # daily-tier variable families (`<family>_<stat>`)
FAMILY_PARM = {f: p for p, f in ALL_PARAMS.items()}     # family -> USGS parameter code
STAT_CODE = {s: c for c, s in STATS.items()}            # "min" -> "00002"
ALLOWED_ROLES = frozenset({"train", "val"})
LAST_DATE = pd.Timestamp(TIME_BLOCKS["val"][1])          # never read a tier row after the val block
# Read by the stamped `prep.add_derived_targets` (its `get(...)` calls), and the derived series that depend on min/max.
DERIVED_INPUTS = ("do_mgl_max", "do_mgl_min", "do_mgl_mean", "temp_c_mean", "temp_c_max")
DERIVED_FROM_MINMAX = {"do_amp_mgl": ("do_mgl_max", "do_mgl_min"), "temp_c_7dadm": ("temp_c_max",)}
DERIVED_CHUNK = 256                                     # sites per proxy call of `add_derived_targets`
assert set(SAME_SENSOR_STATS) | {REF_STAT} <= set(STATS.values())


def masked_variables(variables) -> dict[str, tuple[str, str]]:
    """{cube variable: (family, stat)} for the daily-tier min/max variables among ``variables``. Derived series that are
    not tier variables (e.g. `do_amp_mgl`, `temp_c_7dadm`, `cl_mgl_max`) are not in it."""
    out = {}
    for v in variables:
        for st in SAME_SENSOR_STATS:
            fam = v[: -len(st) - 1]
            if v.endswith("_" + st) and fam in TIER_FAMILIES:
                out[v] = (fam, st)
    return out


def ts_columns(families) -> list[str]:
    return [f"{f}_{st}_ts" for f in sorted(families) for st in ("min", REF_STAT, "max")]


def _date_column(schema) -> str:
    md = schema.pandas_metadata or {}
    idx = [c for c in md.get("index_columns", []) if isinstance(c, str)]
    if idx:
        return idx[0]
    if "date" in schema.names:
        return "date"
    raise ValueError("daily tier file has no date column")


def read_ts(path, columns, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """{column: object array on ``dates`` (None = missing)} for the requested `_ts` columns that the file has.

    It reads the schema, then ONLY the date column and those columns, for rows dated in [dates[0], dates[-1]]. A
    requested column the file lacks is absent from the result."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    columns = list(columns)
    if any(not c.endswith("_ts") for c in columns):
        raise ValueError("only `_ts` columns may be read")
    schema = pq.read_schema(path)
    dcol = _date_column(schema)
    present = [c for c in columns if c in schema.names]
    if not present:
        return {}
    ftype = schema.field(dcol).type
    if not pa.types.is_timestamp(ftype) or ftype.tz is not None:
        raise TypeError(f"{Path(path).name}: date column {dcol!r} is {ftype}, expected a naive timestamp")
    lo = pa.scalar(dates[0].to_datetime64(), type=pa.timestamp("ns")).cast(ftype)
    hi = pa.scalar(dates[-1].to_datetime64(), type=pa.timestamp("ns")).cast(ftype)
    tb = pq.read_table(path, columns=[dcol, *present], filters=(pc.field(dcol) >= lo) & (pc.field(dcol) <= hi),
                       use_threads=False)
    d = pd.DatetimeIndex(tb.column(dcol).to_numpy())
    if d.has_duplicates:
        raise ValueError(f"{Path(path).name}: duplicate dates in the daily tier")
    pos = dates.get_indexer(d)
    if (pos < 0).any():
        raise ValueError(f"{Path(path).name}: {int((pos < 0).sum())} tier dates are not on the cube's daily axis")
    out = {}
    for c in present:
        a = np.full(len(dates), None, dtype=object)
        a[pos] = np.asarray(tb.column(c).to_pylist(), dtype=object)
        out[c] = a
    return out


def sensor_catalog(sites, families) -> tuple[dict, dict]:
    """({site: {(parm_cd, stat_cd): {ts_id: sensor}}}, counts) from the DV series catalog. The sensor of a series is
    its `loc_web_ds`, stripped ("" = the site's default location).

    The read is filtered to ``sites`` and to the min/mean/max series of the ``families``' parameters, so no other
    site's row is materialised. A series id with two different `loc_web_ds` is an error."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    sites = sorted(set(sites))
    assert_no_reserved(sites, where="same-sensor catalog")
    parms = sorted({FAMILY_PARM[f] for f in families})
    stats = sorted(STAT_CODE[s] for s in ("min", REF_STAT, "max"))
    if not sites or not parms:
        return {}, {"n_rows": 0, "n_rows_not_dv": 0, "n_sites": 0}
    flt = pc.field("site_no").isin(sites) & pc.field("parm_cd").isin(parms) & pc.field("stat_cd").isin(stats)
    df = pq.read_table(CATALOG, columns=CATALOG_COLUMNS, filters=flt, use_threads=False).to_pandas()
    n0 = len(df)
    df = df[df["data_type_cd"].astype(str).str.strip().str.lower() == "dv"]
    df = df.assign(sensor=df["loc_web_ds"].fillna("").astype(str).str.strip(),
                   ts_id=df["ts_id"].astype(str).str.strip())
    key = ["site_no", "parm_cd", "stat_cd", "ts_id"]
    n_loc = df.groupby(key)["sensor"].nunique()
    if (n_loc > 1).any():
        raise ValueError(f"DV series catalog: {int((n_loc > 1).sum())} series ids map to more than one loc_web_ds")
    df = df.drop_duplicates(key)
    out = {}
    for s, p, st, t, sen in zip(df["site_no"], df["parm_cd"], df["stat_cd"], df["ts_id"], df["sensor"]):
        out.setdefault(str(s), {}).setdefault((str(p), str(st)), {})[t] = sen
    return out, {"n_rows": len(df), "n_rows_not_dv": n0 - len(df), "n_sites": len(out)}


def to_sensor(a, smap: dict) -> tuple[np.ndarray | None, int]:
    """(sensor labels, site-days with an unknown sensor) for one `_ts` array (None = missing). An id absent from
    ``smap`` becomes ``UNKNOWN + id``: its own sensor, which never equals a catalogued one."""
    if a is None:
        return None, 0
    out = np.full(np.shape(a), None, dtype=object)
    m = np.asarray(pd.notna(a), bool)
    if not m.any():
        return out, 0
    u, inv = np.unique(np.asarray(a[m]).astype(str), return_inverse=True)
    lab = np.array([smap.get(x, UNKNOWN + x) for x in u], dtype=object)
    out[m] = lab[inv]
    unk = np.array([x not in smap for x in u], bool)
    return out, int(unk[inv].sum())


def family_flags(ts: dict, family: str, T: int) -> dict[str, dict]:
    """Per stat in (min, max): bool day arrays from one site's SENSOR arrays keyed `<family>_<stat>_ts` (``read_ts``
    then ``to_sensor``; equality of the arrays is "same sensor"):
    ``has`` (value present), ``own`` (mean present, this stat from another series), ``partner`` (mean present, this
    stat from the mean's series, the other stat not), ``mean_missing[policy]`` (days without a mean that ``policy``
    masks). Under ``policy`` the dropped days are ``own | partner | mean_missing[policy]`` (disjoint parts)."""
    arr = {st: ts.get(f"{family}_{st}_ts") for st in ("min", REF_STAT, "max")}
    has = {st: (np.zeros(T, bool) if a is None else np.asarray(pd.notna(a), bool)) for st, a in arr.items()}

    def same(a, b):
        if arr[a] is None or arr[b] is None:
            return np.zeros(T, bool)
        return has[a] & has[b] & np.asarray(arr[a] == arr[b], bool)

    mean = has[REF_STAT]
    diff = {st: has[st] & mean & ~same(st, REF_STAT) for st in SAME_SENSOR_STATS}
    no_mean = ~mean
    fire_mm = {"mask": no_mean & (has["min"] | has["max"]),
               "pair": no_mean & has["min"] & has["max"] & ~same("min", "max"),
               "keep": np.zeros(T, bool)}
    out = {}
    for st, p in (("min", "max"), ("max", "min")):
        out[st] = {"has": has[st], "own": diff[st], "partner": has[st] & mean & same(st, REF_STAT) & diff[p],
                   "mean_missing": {pol: has[st] & fire_mm[pol] for pol in MEAN_MISSING_POLICIES}}
    return out


def _check_order(data, what: str) -> None:
    if getattr(data, "_bl", None) or getattr(data, "_rows", None):
        raise RuntimeError(f"{what} must run before any baseline, row, tensor or feature is built "
                           "(right after prepare_v2 returns)")


def apply_same_sensor_mask(data, log=print, *, mean_missing: str = DEFAULT_MEAN_MISSING) -> dict:
    """Mask ``data.cube.y`` in place for the daily-tier min/max variables by the same-sensor rule (module docstring).

    ``data`` is what the stamped `prep.prepare_v2` returns, before any baseline, row, tensor or feature. Returns
    counts only:
    - per variable: site-days compared (the statistic has a value in the cube window), masked, sites affected, the
      breakdown own / partner / mean missing, and the counts under every ``mean_missing`` reading;
    - ``site_days_newly_masked``: finite cube values this call set to NaN (0 when re-applied: idempotent).

    Afterwards `data.ref_issue_start` is None until :func:`recompute_after_mask` runs."""
    if mean_missing not in MEAN_MISSING_POLICIES:
        raise ValueError(f"mean_missing must be one of {MEAN_MISSING_POLICIES}")
    _check_order(data, "the same-sensor mask")
    cube = data.cube
    sites = list(cube.sites)
    bad_roles = set(np.asarray(data.roles).tolist()) - ALLOWED_ROLES
    if bad_roles:
        raise PermissionError(f"same-sensor mask: train/val-role sites only (cube has roles {sorted(bad_roles)})")
    if len(cube.dates) and cube.dates[-1] > LAST_DATE:
        raise PermissionError(f"same-sensor mask: the cube runs past {LAST_DATE.date()} (val block end)")
    assert_no_reserved(sites, where="same-sensor mask")
    readable = set(exclude_reserved(sites))                # == sites after the assert; no reserved file is opened
    mv = masked_variables(cube.variables)
    fams = sorted({f for f, _ in mv.values()})
    cols = ts_columns(fams)
    S, T = len(sites), len(cube.dates)
    keys = ("site_days_compared", "site_days_masked", "sites_compared", "sites_affected", "masked_own_sensor_differs",
            "masked_partner_sensor_differs", "masked_mean_missing", "site_days_newly_masked")
    cnt = {v: dict.fromkeys(keys, 0) for v in mv}
    pol = {v: {p: {"site_days_masked": 0, "sites_affected": 0} for p in MEAN_MISSING_POLICIES} for v in mv}
    site_any = np.zeros(S, bool)
    n_read = 0
    cat, cat_info = sensor_catalog(readable, fams) if mv else ({}, {})
    unknown = dict.fromkeys(cols, 0)
    for i, s in enumerate(sites):
        if not mv:
            break
        p = SITE_DIR / f"{s}.parquet"
        ts = {}
        if s in readable and p.exists():
            ts = read_ts(p, cols, cube.dates)
            n_read += 1
        sc = cat.get(s, {})
        sens = {}
        for c, a in ts.items():
            f, st = c[: -len("_ts")].rsplit("_", 1)
            sens[c], n_unk = to_sensor(a, sc.get((FAMILY_PARM[f], STAT_CODE[st]), {}))
            unknown[c] += n_unk
        flags = {f: family_flags(sens, f, T) for f in fams}
        for v, (f, st) in mv.items():
            fl = flags[f][st]
            col = cube.y[i, :, cube.var_index(v)]                                  # view: masked in place
            fin = np.isfinite(col)
            orphan = fin & ~fl["has"]
            if orphan.any():
                raise RuntimeError(f"same-sensor mask: {v} at site {s} has {int(orphan.sum())} finite cube values "
                                   f"without a `{f}_{st}_ts` in the tier (cube and tier differ)")
            drop = fl["own"] | fl["partner"] | fl["mean_missing"][mean_missing]
            c = cnt[v]
            c["site_days_compared"] += int(fl["has"].sum())
            c["site_days_masked"] += int(drop.sum())
            c["sites_compared"] += int(fl["has"].any())
            c["sites_affected"] += int(drop.any())
            c["masked_own_sensor_differs"] += int(fl["own"].sum())
            c["masked_partner_sensor_differs"] += int(fl["partner"].sum())
            c["masked_mean_missing"] += int(fl["mean_missing"][mean_missing].sum())
            c["site_days_newly_masked"] += int((fin & drop).sum())
            for q in MEAN_MISSING_POLICIES:
                dq = fl["own"] | fl["partner"] | fl["mean_missing"][q]
                pol[v][q]["site_days_masked"] += int(dq.sum())
                pol[v][q]["sites_affected"] += int(dq.any())
            col[drop] = np.nan
            site_any[i] |= bool(drop.any())
    for v in mv:
        cnt[v]["by_mean_missing_policy"] = pol[v]
    newly = sum(c["site_days_newly_masked"] for c in cnt.values())
    out = {"rule": RULE, "sensor_key": SENSOR_KEY, "mean_missing": mean_missing,
           "tier_dir": str(Path(SITE_DIR).resolve()), "catalog": {"path": str(Path(CATALOG).resolve()), **cat_info,
                                                                  "site_days_unknown_sensor": unknown},
           "dates": [str(cube.dates[0].date()), str(cube.dates[-1].date())] if T else [],
           "n_sites": S, "n_sites_read": n_read, "n_sites_affected": int(site_any.sum()), "variables": cnt}
    mk = getattr(data, "_same_sensor_mask", None)
    first = mk is None
    if first:
        rs = getattr(data, "ref_issue_start", None)
        mk = {"ref_issue_start_before": None if rs is None else np.array(rs, copy=True), "recomputed": False}
    if first or newly:
        mk["recomputed"] = False
        data.ref_issue_start = None                     # stale: rebuilt by recompute_after_mask
    mk["affected_sites"] = np.flatnonzero(site_any)
    mk["counts"] = out
    data._same_sensor_mask = mk
    for v, c in cnt.items():
        log(f"[same_sensor] {v}: masked {c['site_days_masked']} of {c['site_days_compared']} site-days at "
            f"{c['sites_affected']} of {c['sites_compared']} sites (own {c['masked_own_sensor_differs']}, partner "
            f"{c['masked_partner_sensor_differs']}, mean missing {c['masked_mean_missing']}; newly "
            f"{c['site_days_newly_masked']})")
    log(f"[same_sensor] {out['n_sites_affected']} of {S} sites affected; sensor = loc_web_ds; "
        f"mean_missing={mean_missing!r}; {n_read} tier files read (`_ts` columns only); unknown-sensor site-days "
        f"{sum(unknown.values())}; recompute_after_mask is required next")
    return out


# --------------------------------------------------------------------------------------------- recompute

def _recompute_derived(data) -> dict:
    """Re-run the stamped `prep.add_derived_targets` on a proxy cube of its inputs (site chunks; every step is per site)
    and copy `do_amp_mgl` and `temp_c_7dadm` back. `do_pctsat` and every provisional flag must come back unchanged."""
    from sentinel.models.sonde_v2 import prep

    cube = data.cube
    if not all(v in cube.variables for v in prep.DERIVED):
        return {"skipped": "the cube has no derived targets"}
    if list(prep.DERIVED) != ["do_amp_mgl", "do_pctsat", "temp_c_7dadm"]:
        raise RuntimeError(f"stamped prep.DERIVED changed ({prep.DERIVED}); update DERIVED_FROM_MINMAX")
    jin = [cube.var_index(v) for v in DERIVED_INPUTS]
    jd = {v: cube.var_index(v) for v in prep.DERIVED}
    k0 = len(DERIVED_INPUTS)
    res = {v: {"site_days_before": 0, "site_days_after": 0} for v in DERIVED_FROM_MINMAX}
    S = len(cube.sites)
    for a in range(0, S, DERIVED_CHUNK):
        b = min(S, a + DERIVED_CHUNK)
        pc = Cube(list(cube.sites[a:b]), cube.dates, list(DERIVED_INPUTS), cube.y[a:b][:, :, jin],
                  cube.prov[a:b][:, :, jin])
        proxy = SimpleNamespace(cube=pc, static=data.static.iloc[a:b],
                                clim_mean=np.zeros((b - a, 0, k0)), clim_std=np.zeros((b - a, 0, k0)))
        prep.add_derived_targets(proxy)
        for k, v in enumerate(prep.DERIVED):
            new_y, new_p = pc.y[:, :, k0 + k], pc.prov[:, :, k0 + k]
            old_y = cube.y[a:b, :, jd[v]]
            if not np.array_equal(new_p, cube.prov[a:b, :, jd[v]]):
                raise RuntimeError(f"recomputed provisional flags of {v} differ (the mask never changes flags)")
            if v not in DERIVED_FROM_MINMAX:
                if not np.array_equal(new_y, old_y, equal_nan=True):
                    raise RuntimeError(f"{v} reads no min/max but changed on recompute")
                continue
            ok = np.isfinite(new_y)
            if not np.allclose(new_y[ok], old_y[ok], rtol=1e-6, atol=1e-6) or not np.isfinite(old_y[ok]).all():
                raise RuntimeError(f"recomputed {v} is not a subset of the stamped values")
            res[v]["site_days_before"] += int(np.isfinite(old_y).sum())
            res[v]["site_days_after"] += int(ok.sum())
            cube.y[a:b, :, jd[v]] = new_y
    for r in res.values():
        r["site_days_masked"] = r["site_days_before"] - r["site_days_after"]
    return res


def _per_site_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(S,) all-equal over the remaining axes, NaN == NaN."""
    eq = (a == b) | (np.isnan(a) & np.isnan(b))
    return eq.reshape(eq.shape[0], -1).all(axis=1)


def _compare_windows(data, old_cm, old_cs, old_rs, touched: set) -> dict:
    from sentinel.models.sonde_v2.prep import NEVER

    cube = data.cube
    new_rs = data.ref_issue_start
    V = len(cube.variables)
    if old_rs is None or np.shape(old_rs) != np.shape(new_rs):
        return {"skipped": "no reference window before the mask"}
    clim_ok = (old_cm is not None and old_cs is not None and np.shape(old_cm) == np.shape(data.clim_mean)
               and np.shape(old_cs) == np.shape(data.clim_std) and np.shape(old_cm)[-1] == V)
    out = {}
    for j, v in enumerate(cube.variables):
        o, n = np.asarray(old_rs[:, j]), np.asarray(new_rs[:, j])
        same_start = o == n
        same_clim = (_per_site_equal(old_cm[:, :, j], data.clim_mean[:, :, j])
                     & _per_site_equal(old_cs[:, :, j], data.clim_std[:, :, j])) if clim_ok else None
        if v not in touched:
            if not same_start.all() or (same_clim is not None and not same_clim.all()):
                raise RuntimeError(f"recompute changed {v}, which the same-sensor mask does not touch")
            continue
        out[v] = {"site_vars_issue_start_changed": int((~same_start).sum()),
                  "site_vars_issue_start_later": int(((n > o) & (o < NEVER) & (n < NEVER)).sum()),
                  "site_vars_lost_reference_climatology": int(((o < NEVER) & (n >= NEVER)).sum()),
                  "site_vars_gained_reference_climatology": int(((o >= NEVER) & (n < NEVER)).sum()),
                  "site_vars_climatology_changed": None if same_clim is None else int((~same_clim).sum())}
    return out


def _retention(data, affected) -> dict:
    """Affected sites that the stamped `prepare_data` would have dropped (no variable of `V2_VARS` with a finite
    training-years climatology, stamped `climatology`) had the mask come first. They stay in the cube."""
    from sentinel.models.sonde_v2.prep import NEVER, V2_VARS

    cube = data.cube
    aff = np.asarray(affected, dtype=np.int64)
    base = [v for v in V2_VARS if v in cube.variables]
    out = {"n_sites_checked": int(aff.size), "n_sites_prepare_data_would_drop": 0,
           "n_of_those_with_a_usable_issue_day": 0}
    if not aff.size or not base:
        return out
    jb = [cube.var_index(v) for v in base]
    sub = Cube([cube.sites[i] for i in aff], cube.dates, base, cube.y[np.ix_(aff, np.arange(len(cube.dates)), jb)],
               cube.prov[np.ix_(aff, np.arange(len(cube.dates)), jb)])
    cm, _ = climatology(sub)
    lost = aff[~np.isfinite(cm).any(axis=(1, 2))]
    out["n_sites_prepare_data_would_drop"] = int(lost.size)
    if lost.size and data.ref_issue_start is not None:
        out["n_of_those_with_a_usable_issue_day"] = int((np.asarray(data.ref_issue_start)[lost] < NEVER)
                                                         .any(axis=1).sum())
    return out


def recompute_after_mask(data, log=print) -> dict:
    """Recompute, with the stamped functions and no stamped edit, what `prepare_v2` derived from the unmasked min/max:
    - the derived targets `do_amp_mgl` and `temp_c_7dadm`;
    - the reference-window climatology, the issue rule `ref_issue_start` and its eligibility
      (`prep.apply_reference_window_climatology`).

    Then count the affected sites that `prepare_data`'s training-climatology rule would have dropped (the one
    remaining dependence). Returns counts only. Must run after :func:`apply_same_sensor_mask` and before any baseline,
    row, tensor or feature."""
    from sentinel.models.sonde_v2 import prep

    mk = getattr(data, "_same_sensor_mask", None)
    if mk is None:
        raise RuntimeError("recompute_after_mask: apply_same_sensor_mask has not been applied to this data")
    if mk.get("recomputed") and "recompute" in mk:          # nothing masked since: the state is already consistent
        log("[same_sensor] already recomputed after the last mask; nothing to do")
        return mk["recompute"]
    _check_order(data, "recompute_after_mask")
    cube = data.cube
    touched = set(masked_variables(cube.variables)) | {v for v in DERIVED_FROM_MINMAX if v in cube.variables}
    out = {"derived": _recompute_derived(data)}
    old_cm, old_cs = data.clim_mean, data.clim_std
    prep.apply_reference_window_climatology(data)
    out["reference_window"] = _compare_windows(data, old_cm, old_cs, mk["ref_issue_start_before"], touched)
    del old_cm, old_cs
    out["site_retention"] = _retention(data, mk["affected_sites"])
    mk["recomputed"] = True
    mk["recompute"] = out
    for v, r in out["derived"].items():
        if isinstance(r, dict):
            log(f"[same_sensor] derived {v}: {r['site_days_masked']} site-days became missing")
    for v, r in out["reference_window"].items():
        if isinstance(r, dict):
            log(f"[same_sensor] {v}: issue start changed at {r['site_vars_issue_start_changed']} site-variables "
                f"(lost {r['site_vars_lost_reference_climatology']}, gained "
                f"{r['site_vars_gained_reference_climatology']} a reference climatology)")
    sr = out["site_retention"]
    msg = (f"[same_sensor] site retention: {sr['n_sites_prepare_data_would_drop']} of {sr['n_sites_checked']} affected "
           f"sites have no finite training-years climatology after the mask")
    if sr["n_sites_prepare_data_would_drop"]:
        msg += (f" ({sr['n_of_those_with_a_usable_issue_day']} with a usable issue day); they stay in the cube: "
                "LEAD RULING NEEDED")
    log(msg)
    return out
