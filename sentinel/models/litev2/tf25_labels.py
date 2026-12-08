# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TF25 chip labels by the frozen national-2b label rules (block TF25, ``docs/preregistration/lite_round3_amendment.md``
entry 23; lead rulings round 3 part 2, E9 and F2).

Code only: this module reads no file. It is called once, inside M7's sealed TF25 look, on the ``results`` frame of
``sentinel/data/wqp_v2.py:load_wqp_v2(targets=LOADER_TARGETS, columns=LOADER_COLUMNS)``.

**Rule, in order** (source of each step; no frozen rule is re-written here)

1. *TF25 sites, dates and windows* — new code, :func:`tf25_labels` / :func:`label_column`; keys only, run on the
   loader's frame before any other step, so nothing outside a TF25 window is processed further. A result row is kept
   when its ``site_id`` is the chip's own ``site_id``, its local sample date is in ``[DATE_MIN, DATE_MAX]`` and within
   ``WINDOW_D[label]`` days of the chip's ``naip_date`` (both edges included; Secchi 7, every other label 1;
   ``sentinel/models/litev2/tf25.py``), and the (chip, label) cell is one of the locked pairs. The label column of a
   row is national-2b's: the WQP target from the characteristic name (``sentinel/data/matchups.py:NAME_TO_TARGET``,
   as ``wqp_surface_samples`` assigns it); for turbidity, the unit (``labels2b.py:RECOVERED``: FNU -> ``turb_fnu``,
   NTRU -> ``turb_ntru``; any other unit stays ``turbidity``, where ``lite/data.py:harmonise`` keeps NTU only).
   Guards (:class:`TF25LabelError`, raised before any label is computed): every kept row's partition is one of
   ``tf25.py:TARGET_VARS[label]`` (the partitions the lock was keyed on), and no censored result carries a value (the
   harmonised tables store a censored value as NaN with the limit in ``detection_limit``).
2. *Surface rule* — ``sentinel/models/litev2/wqp_rule.py:sample_table`` -> ``sentinel/models/orbit/wqp_surface.py:
   surface_table`` -> the unchanged ``sentinel/data/matchups.py:wqp_surface_samples``: QC filter (``qc_class`` /
   ``status_class``); a surface result has ``depth_m`` <= 1.0 m or unknown and is never flagged "bottom"; Secchi is
   exempt; one sample = median of its surface results over (site_id, date, target, characteristic, unit). A sample
   without a surface result is dropped (``no_surface_result``; ``no_qc_passed_result`` when the reader forms no sample
   at all, as ``labels2b.py:rederive_frozen`` names it). The guard of ``wqp_surface.py:apply``
   (``wqp_surface.py:check_depth_read``) runs on the kept rows.
3. *Frozen harmonisation* — ``sentinel/models/lite/data.py:harmonise`` for secchi / turbidity / tss / chla (documented
   unit factors; censored samples, missing values and values outside ``lite/data.py:BOUNDS`` dropped; for these four
   targets those bounds equal ``labels2b.py:BOUNDS``, checked at call time) and
   ``sentinel/models/litev2/labels2b.py:recovered_uncensored`` for turb_fnu / turb_ntru / ssc (``RECOVERED`` units,
   ``labels2b.py:BOUNDS``; censored samples and missing values dropped). A censored result is never a label value.
4. *Chip label* — log10 of the median over the chip's samples of a label column; ``n_<t>`` = number of those samples:
   ``lite/data.py:chip_labels`` (four original labels) and ``labels2b.py:recovered_uncensored`` (three recovered
   labels). A (chip, label) cell outside the locked pairs is NaN with ``n_<t>`` = 0.
5. ``dt_label_days`` — sample date minus NAIP date (days) of the kept sample nearest the image over the seven labels
   (the sign of ``litev2/rows.py:national_rows``); a tie goes to the earlier sample.

**The intended difference from national-2b** is the window and the loader: ``tf25.py:WINDOW_D`` for every chip
(national-2b: ±1 d everywhere, Secchi ±7 d on the ±7 d build only), and ``load_wqp_v2`` (harmonised partitions only;
same-day duplicate samples of stations within 100 m merged into the smallest site_id) in place of
``matchups.py:load_wqp('processed')`` plus M2's on-disk side table.

**Not mirrored exactly, and why**
- The national builds joined samples to chips by coordinates (``point_key``), so co-located site ids pooled their
  samples into one chip. TF25 chips and pairs are keyed by ``site_id``, and a label never comes from another site id.
- national-2b applied the surface rule through ``wqp_rule.py:apply_rule`` on M2's on-disk side table (built from v1
  rows, sidecars included). Here the same reader runs in memory on the window rows, as national-2b's own 4-state
  re-derivation does (``rederive_frozen``). A sample's value depends on its own results only, so values agree; a
  sample held only by a sidecar file is invisible here instead of being dropped as ``no_qc_passed_result``.
- ``lite/data.py:harmonise`` is given the rows of the four original labels only (national-2b: every row, through
  ``labels2b.py:chip_table``). It drops ssc rows and FNU / NTRU turbidity rows row by row, so values are identical;
  its drop report just no longer counts recovered rows as unit drops. ``chip_table``'s refusal of an empty result is
  not kept (an empty block gives NaN labels).
- The rows ``recovered_uncensored`` keeps (needed for ``dt_label_days`` only) are found by calling it once more with
  every (chip, sample) row as its own chip, so its filter is not re-written; per-chip counts are checked against it.
- national-2b's sample date of a national chip came from the four original targets (``chip_labels``); here all seven
  labels count.
- national-2b built no recovered label on a test-role chip and ``y_turb_ntru`` on training rows only (role policy, not
  a label rule). TF25 builds every label its locked pairs list; which cells are scored is the look's decision.
  Censored training rows (``cens_*`` / ``lim_*``) are not built.
- The national builds also limited sample dates (2010-01-01 to 2024-01-31); the TF25 analogue is the pinned
  ``[DATE_MIN, DATE_MAX]`` of ``tf25.py`` (the lock's date window), applied in step 1.

Protected values: logs and the report hold counts only; no label value is printed or summarised here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ...data import matchups as M
from ...data import wqp_v2 as V2
from ..lite import data as D
from ..orbit import wqp_surface as WS
from . import labels2b as L
from . import tf25 as T
from . import wqp_rule as WR

LABELS = tuple(c[2:] for c in L.Y_COLS)          # secchi, turbidity, turb_fnu, tss, ssc, chla, turb_ntru
Y_COLS = tuple(L.Y_COLS)
N_COLS = tuple(f"n_{t}" for t in LABELS)
OUT_COLS = ("uid", *Y_COLS, *N_COLS, "dt_label_days")
# WQP targets (matchups.WQP_TARGETS keys) holding every characteristic name of the seven label columns
LOADER_TARGETS = ("secchi", "turbidity", "tss", "ssc", "chla")
# load_wqp_v2's DEFAULT_COLUMNS plus every column labels2b.harmonised_results reads (matchups.RESULT_KEEP + depth_m,
# censor_type). load_wqp_v2 reads only the names a partition has: qc_class and the WQX depth fields are not in the
# harmonised schema, but if they ever were, the surface rule's QC filter and WQX-depth guard would see them as in
# national-2b. "date" and "variable" are made by load_wqp_v2 itself (passing "variable" would break its insert).
LOADER_COLUMNS = tuple(dict.fromkeys((*V2.DEFAULT_COLUMNS,
                                      *(c for c in M.RESULT_KEEP if c not in ("date", "variable")),
                                      "depth_m", "censor_type")))
CHIP_COLS = ("uid", "naip_chip_id", "site_id", "naip_date", "water_body", "site_class")
PAIR_COLS = ("site_id", "item_id", "target", "uid")
# columns the rule needs from the loader's frame (plus "date" or "activity_start_date")
RESULT_COLS = ("variable", "site_id", "characteristic", "unit", "value", "censored", "depth_m",
               "activity_relative_depth", "status_class")
LABEL_UNIT = {**{t: D.TARGET_UNIT[t] for t in D.TARGETS}, **{n: u for n, (_t, u, _b) in L.RECOVERED.items()}}
STEP1 = ("outside_tf25_dates", "outside_every_window", "in_window_of_cells_not_in_pairs", "kept")
# metadata columns lite.data.chip_labels carries through (its meta_cols); TF25 uses none of them
_CHIP_LABELS_META = ("site_id", "lat", "lon", "state", "site_class", "naip_item_id", "naip_date", "naip_year",
                     "gsd_m", "chip_crs", "chip_left", "chip_top", "naip_shard", "organization", "huc8", "name",
                     "s2_chip_id", "dt_days_s2_naip")
_SEP = "\x1f"
RULE = ("TF25 labels: national-2b label rules (wqp_rule.sample_table surface rule; lite.data.harmonise and "
        "lite.data.chip_labels for secchi/turbidity/tss/chla; labels2b.recovered_uncensored for "
        "turb_fnu/turb_ntru/ssc; log10 of the median of samples per (chip, label)) on load_wqp_v2 rows of the "
        "chip's own site_id, dated in [tf25.DATE_MIN, tf25.DATE_MAX] and within tf25.WINDOW_D days of the chip's "
        "NAIP date (Secchi 7, others 1); only (chip, label) cells of the locked pairs are labelled")


class TF25LabelError(RuntimeError):
    """TF25 labels cannot be built as ruled (inputs that break the rule's assumptions)."""


def label_column(target: pd.Series, unit: pd.Series) -> pd.Series:
    """national-2b label column of each row: the WQP target, except turbidity FNU / NTRU (``labels2b.RECOVERED``).
    NaN for a target that feeds no label column. Units are compared stripped, as the frozen functions compare them."""
    u = unit.fillna("").astype(str).str.strip().to_numpy()
    lab = target.where(target.isin(LOADER_TARGETS)).astype(object)
    for name, (tgt, un, _b) in L.RECOVERED.items():
        lab = lab.mask((target == tgt).to_numpy() & (u == un), name)
    return lab


def _wqp_target(df: pd.DataFrame) -> pd.Series:
    """WQP target as ``matchups.wqp_surface_samples`` assigns it (characteristic name, else a target-named variable)."""
    t = df["characteristic"].astype(str).map(M.NAME_TO_TARGET)
    if "variable" in df.columns:
        t = t.fillna(df["variable"].where(df["variable"].isin(M.WQP_TARGETS)))
    return t


def _flag(s: pd.Series) -> np.ndarray:
    return s.astype("boolean").fillna(False).to_numpy(bool)


def _check_constants() -> None:
    if set(LABELS) != set(T.WINDOW_D) or set(LABELS) != set(T.TARGET_VARS):
        raise TF25LabelError("labels2b.Y_COLS, tf25.WINDOW_D and tf25.TARGET_VARS name different label columns")
    if any(tuple(L.BOUNDS[t]) != tuple(D.BOUNDS[t]) for t in D.TARGETS):
        raise TF25LabelError("lite.data.BOUNDS and labels2b.BOUNDS differ for an original target")
    if set(LOADER_TARGETS) != {*D.TARGETS, *(tgt for tgt, _u, _b in L.RECOVERED.values())}:
        raise TF25LabelError("LOADER_TARGETS is not the set of WQP targets of the seven label columns")


def _chip_frame(chips: pd.DataFrame) -> pd.DataFrame:
    miss = [c for c in CHIP_COLS if c not in chips.columns]
    if miss:
        raise TF25LabelError(f"chips: column(s) {miss} missing")
    if chips["uid"].isna().any() or chips["site_id"].isna().any():
        raise TF25LabelError("chips: a chip without uid or site_id")
    ch = pd.DataFrame({"uid": chips["uid"].astype(str).to_numpy(), "site_id": chips["site_id"].astype(str).to_numpy(),
                       "naip_date": pd.to_datetime(chips["naip_date"], errors="coerce").dt.normalize().to_numpy()})
    if ch["uid"].duplicated().any():
        raise TF25LabelError(f"chips: {int(ch['uid'].duplicated().sum())} duplicate uid(s)")
    if ch["naip_date"].isna().any():
        raise TF25LabelError(f"chips: {int(ch['naip_date'].isna().sum())} naip_date value(s) are not dates")
    return ch


def _pair_cells(ch: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(unique (uid, label) cells of the locked pairs that map to a chip, number of pair rows without a chip)."""
    miss = [c for c in PAIR_COLS if c not in pairs.columns]
    if miss:
        raise TF25LabelError(f"pairs: column(s) {miss} missing")
    lab = pairs["target"].astype(str)
    bad = sorted(set(lab) - set(LABELS))
    if bad:
        raise TF25LabelError(f"pairs: unknown target(s) {bad}; label columns are {list(LABELS)}")
    has = pairs["uid"].notna().to_numpy() & pairs["uid"].astype(str).isin(set(ch["uid"])).to_numpy()
    p = pd.DataFrame({"uid": pairs["uid"].astype(str).to_numpy(), "site_id": pairs["site_id"].astype(str).to_numpy(),
                      "label": lab.to_numpy()})[has]
    other = p["uid"].map(ch.set_index("uid")["site_id"]).to_numpy() != p["site_id"].to_numpy()
    if other.any():
        raise TF25LabelError(f"pairs: {int(other.sum())} pair row(s) name a site other than their chip's site_id")
    return p[["uid", "label"]].drop_duplicates().reset_index(drop=True), int((~has).sum())


def _by_label(labels, mask=None) -> dict:
    s = pd.Series(np.asarray(labels, dtype=object))
    if mask is not None:
        s = s[np.asarray(mask, bool)]
    vc = s.value_counts()
    return {t: int(vc.get(t, 0)) for t in LABELS}


def _plain(obj):
    """The report as plain JSON types (numpy integers of the frozen reports become int)."""
    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    return json.loads(json.dumps(obj, default=conv))


def tf25_labels(chips: pd.DataFrame, pairs: pd.DataFrame, results: pd.DataFrame, *,
                log=print) -> tuple[pd.DataFrame, dict]:
    """(one row per chip in ``chips`` order: ``uid``, the seven ``y_*`` columns (log10), ``n_<t>``,
    ``dt_label_days``; a report of counts by step and label column). The rule is in the module docstring.

    ``chips``: one row per TF25 chip (``uid``, ``naip_chip_id``, ``site_id``, ``naip_date`` 'YYYY-MM-DD',
    ``water_body``, ``site_class``). ``pairs``: the locked (``site_id``, ``item_id``, ``target``) keys with the
    ``uid`` of their chip (a pair row without a chip is counted and ignored). ``results``: the unfiltered ``results``
    frame of ``load_wqp_v2(targets=LOADER_TARGETS, columns=LOADER_COLUMNS)``."""
    _check_constants()
    ch = _chip_frame(chips)
    cells, n_pairs_no_chip = _pair_cells(ch, pairs)
    miss = [c for c in RESULT_COLS if c not in results.columns]
    if "date" not in results.columns and "activity_start_date" not in results.columns:
        miss.append("date")
    if miss:
        raise TF25LabelError(f"results: column(s) {miss} missing (load with columns=LOADER_COLUMNS)")
    ids = ch["uid"]

    # ---- step 1: the chip's own site, the TF25 dates and the pinned window (keys only; before any other step)
    at = results["site_id"].astype(str).isin(set(ch["site_id"])).to_numpy()
    sub = results[at].reset_index(drop=True)
    site = sub["site_id"].astype(str)
    date = pd.to_datetime(sub["date"] if "date" in sub.columns else sub["activity_start_date"],
                          errors="coerce").dt.normalize()
    target = _wqp_target(sub)
    label = label_column(target, sub["unit"])
    no_label = label.isna().to_numpy()
    no_date = ~no_label & date.isna().to_numpy()
    in_dates = (~no_label & date.notna().to_numpy() & (date >= pd.Timestamp(T.DATE_MIN)).to_numpy()
                & (date <= pd.Timestamp(T.DATE_MAX)).to_numpy())
    tid = pd.Series(np.where(in_dates, site + _SEP + date.dt.strftime("%Y-%m-%d") + _SEP + label.fillna(""), None),
                    dtype=object)
    tri = pd.DataFrame({"tid": tid, "site_id": site, "date": date, "label": label})[in_dates].drop_duplicates("tid")
    allc = ch.merge(pd.DataFrame({"label": list(LABELS)}), how="cross")
    allc["in_pairs"] = (allc["uid"] + _SEP + allc["label"]).isin(set(cells["uid"] + _SEP + cells["label"])).to_numpy()
    lk = tri.merge(allc, on=["site_id", "label"], how="inner")
    lk["dt"] = (lk["date"] - lk["naip_date"]).dt.days.astype("int64")
    lk = lk[lk["dt"].abs().to_numpy() <= lk["label"].map(T.WINDOW_D).to_numpy(int)]
    lin = lk[lk["in_pairs"].to_numpy(bool)].reset_index(drop=True)
    kept1 = tid.isin(set(lin["tid"])).to_numpy()
    status = np.select([~in_dates, kept1, tid.isin(set(lk["tid"])).to_numpy()],
                       ["outside_tf25_dates", "kept", "in_window_of_cells_not_in_pairs"], "outside_every_window")
    status[no_label | no_date] = ""
    rows1 = sub[kept1].reset_index(drop=True)
    lab1 = label[kept1].reset_index(drop=True)
    allowed = {f"{t}{_SEP}{v}" for t, vs in T.TARGET_VARS.items() for v in vs}
    wrong = ~(lab1.astype(str) + _SEP + rows1["variable"].astype(str)).isin(allowed).to_numpy()
    if wrong.any():
        raise TF25LabelError(f"{int(wrong.sum())} window rows come from a partition outside tf25.TARGET_VARS of their "
                             f"label column: {_by_label(lab1, wrong)}")
    # A censored result carries no value in the frozen convention: matchups.wqp_surface_samples aggregates with
    # "censored values stay NaN with detection limits", and lite.data.harmonise documents that every censored result
    # of national-2b had a NaN value. Some 2024+ harmonised rows carry a value on a censored result (found by the
    # label-free checks of review F3 before the FREEZE). The value is set to NaN here, so the unchanged frozen chain
    # sees national-2b's input convention: such a value never enters a sample median and never becomes a label.
    cens_val = _flag(rows1["censored"]) & pd.to_numeric(rows1["value"], errors="coerce").notna().to_numpy()
    censored_values_cleared = _by_label(lab1, cens_val)
    if cens_val.any():
        rows1 = rows1.copy()
        rows1.loc[cens_val, "value"] = np.nan
    if (_flag(rows1["censored"]) & pd.to_numeric(rows1["value"], errors="coerce").notna().to_numpy()).any():
        raise TF25LabelError("a censored window result still carries a value")
    key = WS.sample_key(pd.DataFrame({"site_id": site[kept1], "date": date[kept1], "target": target[kept1],
                                      "characteristic": sub.loc[kept1, "characteristic"],
                                      "unit": sub.loc[kept1, "unit"].fillna("").astype(str)}))
    skey = pd.DataFrame({"sample_key": key.to_numpy(), "tid": tid[kept1].to_numpy()}).drop_duplicates()
    if skey["sample_key"].duplicated().any():
        raise TF25LabelError("a sample key maps to two (site, date, label) keys")
    link = lin.merge(skey, on="tid", how="inner")[["sample_key", "uid", "label", "naip_date", "dt"]]
    log(f"[tf25_labels] step 1: {int(at.sum())} of {len(results)} result rows at {ch['site_id'].nunique()} TF25 "
        f"sites; {int(kept1.sum())} rows in {skey['sample_key'].nunique()} samples inside a pinned window of a locked "
        f"(chip, label) cell; {len(link)} chip-sample rows")

    # ---- step 2: surface rule (wqp_rule.sample_table -> orbit.wqp_surface.surface_table; the unchanged reader)
    smp = WR.sample_table(rows1)
    if not smp["sample_key"].isin(set(skey["sample_key"])).all():
        raise TF25LabelError("the surface rule returned a sample that step 1 did not select")
    found = link["sample_key"].isin(set(smp["sample_key"])).to_numpy()
    rows = link[found].merge(smp, on="sample_key", how="inner", validate="many_to_one")
    surface = rows["surface"].to_numpy(bool)
    kept = rows[surface].reset_index(drop=True)
    # dtypes only (an empty reader output has object columns): values are not changed
    kept = kept.astype({"value": float, "censored": bool, "dt": "int64", "sample_depth_m": float})
    WS.check_depth_read(kept, "TF25 window rows")
    log(f"[tf25_labels] step 2 (surface rule): {len(kept)} of {len(link)} chip-sample rows kept; "
        f"{int((~found).sum())} no_qc_passed_result, {int((~surface).sum())} no_surface_result")

    # ---- step 3: frozen harmonisation; step 4: median per (chip, label), log10 (frozen functions, unchanged)
    k = kept.rename(columns={"uid": "naip_chip_id", "dt": "dt_days_naip"})
    orig = k[k["label"].isin(D.TARGETS).to_numpy()].reset_index(drop=True)
    s, hrep = D.harmonise(orig)
    if len(s):
        lab4 = D.chip_labels(s.assign(**{c: np.nan for c in _CHIP_LABELS_META if c not in s.columns}))
        lab4 = lab4.set_index("naip_chip_id")
    else:
        lab4 = pd.DataFrame(columns=[*(f"y_{t}" for t in D.TARGETS), *(f"n_{t}" for t in D.TARGETS)], dtype=float)
    rec = k[k["label"].isin(tuple(L.RECOVERED)).to_numpy()].reset_index(drop=True)
    rtab, rrep = L.recovered_uncensored(rec)
    # the rows recovered_uncensored keeps: the same function, with every (chip, sample) row as its own "chip"
    per_row, _ = L.recovered_uncensored(rec.assign(naip_chip_id=np.arange(len(rec)).astype(str)))
    rec_used = []
    for name in L.RECOVERED:
        r = per_row.index[per_row[f"n_{name}"].to_numpy() > 0].astype(int)
        a = {str(c): int(v) for c, v in rec.loc[r, "naip_chip_id"].value_counts().items()}
        b = {str(c): int(v) for c, v in rtab.loc[rtab[f"n_{name}"].to_numpy() > 0, f"n_{name}"].items()}
        if a != b:
            raise TF25LabelError(f"{name}: rows kept per chip differ from recovered_uncensored's n_{name}")
        rec_used.append(rec.loc[r, ["naip_chip_id", "dt_days_naip"]])

    out = pd.DataFrame({"uid": chips["uid"].to_numpy()})
    y, n = {}, {}
    for t in D.TARGETS:
        y[t] = pd.to_numeric(lab4[f"y_{t}"].reindex(ids), errors="coerce").to_numpy(float)
        n[t] = pd.to_numeric(lab4[f"n_{t}"].reindex(ids), errors="coerce").fillna(0).to_numpy(int)
    for name in L.RECOVERED:
        y[name] = rtab[f"y_{name}"].reindex(ids).to_numpy(float)
        n[name] = rtab[f"n_{name}"].reindex(ids).fillna(0).to_numpy(int)
    in_pairs = {t: ids.isin(set(cells.loc[cells["label"] == t, "uid"])).to_numpy() for t in LABELS}
    for t in LABELS:
        if (np.isfinite(y[t]) & ~in_pairs[t]).any() or (np.isfinite(y[t]) != (n[t] > 0)).any():
            raise TF25LabelError(f"{t}: a label outside the locked pairs, or labels and sample counts disagree")
        out[f"y_{t}"] = y[t]
    for t in LABELS:
        out[f"n_{t}"] = n[t]
    used = pd.concat([s[["naip_chip_id", "dt_days_naip"]], *rec_used], ignore_index=True)
    used["dt_days_naip"] = used["dt_days_naip"].astype("int64")
    used = used.assign(_a=used["dt_days_naip"].abs()).sort_values(["naip_chip_id", "_a", "dt_days_naip"],
                                                                  kind="mergesort")
    out["dt_label_days"] = used.groupby("naip_chip_id")["dt_days_naip"].first().reindex(ids).to_numpy(float)
    out = out[list(OUT_COLS)]

    # ---- report (counts only)
    lab_sub = label.to_numpy(object)
    link_lab, rows_lab, kept_lab = (link["label"].to_numpy(object), rows["label"].to_numpy(object),
                                    kept["label"].to_numpy(object))
    by = {}
    for t in LABELS:
        if t in D.TARGETS:
            h = {"rows_in": int((orig["label"] == t).sum()), "dropped_unit": hrep["dropped_unit"][t],
                 "dropped_censored": hrep["dropped_censored"][t],
                 "dropped_missing_value": hrep["dropped_missing_value"][t],
                 "dropped_out_of_bounds": hrep["dropped_bounds"][t], "rows_kept": int((s["target"] == t).sum())}
        else:
            r_in, r = int((rec["label"] == t).sum()), rrep[t]
            h = {"rows_in": r_in, "dropped_unit": r_in - r["rows"], "dropped_censored": r["censored"],
                 "dropped_missing_value": r["missing_value"], "dropped_out_of_bounds": r["out_of_bounds"],
                 "rows_kept": r["kept_rows"]}
        by[t] = {
            "step1_sites_dates_window": {
                "result_rows_at_chip_sites": int((lab_sub == t).sum()),
                **{f"result_rows_{st}": int(((lab_sub == t) & (status == st)).sum()) for st in STEP1},
                "samples_kept": int(skey["tid"].isin(set(lin.loc[lin["label"] == t, "tid"])).sum()),
                "chip_sample_rows": int((link_lab == t).sum())},
            "step2_surface_rule": {
                "rows_in": int((link_lab == t).sum()),
                "dropped_no_qc_passed_result": int(((link_lab == t) & ~found).sum()),
                "dropped_no_surface_result": int(((rows_lab == t) & ~surface).sum()),
                "rows_kept": int((kept_lab == t).sum())},
            "step3_frozen_harmonise": h,
            "step4_chip_median": {"cells_in_pairs": int(in_pairs[t].sum()),
                                  "cells_with_label": int(np.isfinite(y[t]).sum()),
                                  "cells_in_pairs_without_label": int((in_pairs[t] & ~np.isfinite(y[t])).sum())}}
    labelled = {t: by[t]["step4_chip_median"]["cells_with_label"] for t in LABELS}
    report = {
        "rule": RULE, "surface_rule": WR.RULE, "loader_rule": V2.RULE, "window_days": dict(T.WINDOW_D),
        "date_range": [T.DATE_MIN, T.DATE_MAX], "label_unit": dict(LABEL_UNIT),
        "loader": {"function": "sentinel.data.wqp_v2.load_wqp_v2", "targets": list(LOADER_TARGETS),
                   "columns": list(LOADER_COLUMNS)},
        "n_chips": len(ch), "n_pair_cells": len(cells), "n_pair_rows_without_chip": n_pairs_no_chip,
        "n_result_rows": len(results), "n_result_rows_at_tf25_sites": int(at.sum()),
        "n_result_rows_at_tf25_sites_without_label_column": int(no_label.sum()),
        "n_result_rows_at_tf25_sites_without_date": int(no_date.sum()),
        "n_chips_with_a_label": int(np.column_stack([np.isfinite(y[t]) for t in LABELS]).any(axis=1).sum()),
        "cells_with_label": labelled,
        "censored_window_results_value_cleared": censored_values_cleared,
        "by_target": by,
        "frozen_reports": {"lite.data.harmonise": hrep, "labels2b.recovered_uncensored": rrep},
        "notes": {"rows": "step 1 counts result rows; steps 2-3 count (chip, sample) rows, as national-2b's records",
                  "no_qc_passed_result": "the unchanged reader formed no sample: every result QC-rejected or, for a "
                                         "non-Secchi target, flagged bottom (labels2b.rederive_frozen's naming)"},
    }
    log(f"[tf25_labels] labelled (chip, label) cells: {labelled}")
    return out, _plain(report)


__all__ = ["LABELS", "Y_COLS", "N_COLS", "OUT_COLS", "LOADER_TARGETS", "LOADER_COLUMNS", "CHIP_COLS", "PAIR_COLS",
           "RESULT_COLS", "LABEL_UNIT", "STEP1", "RULE", "TF25LabelError", "label_column", "tf25_labels"]
